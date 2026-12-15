# Targeted-regression specificity check (review 6 asked whether each test detects ITS defect, not an interface change).
# For every mutant: copy the CURRENT code into a temporary overlay, revert exactly one fix by a single textual edit,
# and run only the test(s) aimed at that fix. A mutant must make its test fail; the unmutated control must pass.
# Interfaces are unchanged by every mutant, so a failure cannot come from a missing function or a changed signature.
#   <statsenv>/bin/python -m experiments.confirm.mutation_check  -> results/heldout/phase3_power_design/mutation_check.json
# Not covered (operational, fails closed either way): atomic publication of logits.json; no test simulates a
# crash in the middle of that write.
# Read-only for the repository except the output JSON; the overlay links data/outputs/checkpoints read-only by symlink.
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REAL = Path(__file__).resolve().parents[2]
LINKS = ["checkpoints", "configs", "data", "environment", "geometry", "guidance", "outputs", "perception", "planning",
         "results", "trajectory_planner"]
E2E, UNIT = "experiments/confirm/test_e2e_confirm.py", "experiments/confirm/test_launcher.py"
MUTANTS = [
    ("B1: analysis trusts the audit's population fields", "experiments/confirm/analyze.py",
     "    if diff:\n        raise SystemExit(f\"audit population fields differ",
     "    if False:\n        raise SystemExit(f\"audit population fields differ",
     [f"{E2E}::test_audit_population_fields_cannot_change_the_analysed_population"]),
    ("B1: population digest not part of the binding", "experiments/confirm/analyze.py",
     '"expected_records", "population_sha256")', '"expected_records")',
     [f"{E2E}::test_audit_population_fields_cannot_change_the_analysed_population"]),
    ("B1: population lists not checked for a partition", "experiments/confirm/audit.py",
     '    el, fr = pop["eligible_positions"], pop["free_positions"]\n',
     '    return\n    el, fr = pop["eligible_positions"], pop["free_positions"]\n',
     [f"{E2E}::test_population_lists_must_partition_the_frozen_positions"]),
    ("B2: complete-population check removed", "experiments/confirm/prepare.py",
     '    lo, hi = seed_range\n    expected = [f"{SPLIT}_{s:06d}" for s in range(lo, hi)]',
     '    return\n    lo, hi = seed_range\n    expected = [f"{SPLIT}_{s:06d}" for s in range(lo, hi)]',
     [f"{E2E}::test_missing_candidate_seeds_are_refused",
      f"{E2E}::test_complete_population_is_rechecked_at_inputs_freeze"]),
    ("B2: metadata coverage not checked (split still checked)", "experiments/confirm/prepare.py",
     "    if miss:\n        raise SystemExit(f\"candidate population incomplete",
     "    if False:\n        raise SystemExit(f\"candidate population incomplete",
     [f"{E2E}::test_missing_candidate_seeds_are_refused"]),
    ("resumption: finished batches recomputed", "experiments/confirm/prepare.py",
     "            if f.exists():\n                if not batch_ok(f, ids, provenance):",
     "            if False:\n                if not batch_ok(f, ids, provenance):",
     [f"{E2E}::test_detector_inference_resumes_across_batches"]),
    ("resumption: batch content digest not verified", "experiments/confirm/prepare.py",
     ' and str(z["logits_sha256"]) == logits_digest(lg))', ")",
     [f"{E2E}::test_resumption_across_batches_refuses_other_environment_or_altered_batch"]),
    ("resumption: provenance not compared", "experiments/confirm/prepare.py",
     ' and json.loads(str(z["provenance"])) == provenance', "",
     [f"{E2E}::test_resumption_across_batches_refuses_other_environment_or_altered_batch"]),
    ("descriptives: trajectory p95 computed as p90", "experiments/confirm/analyze.py",
     '"path_p95_trajectory_m": float(np.percentile(pl, 95))', '"path_p95_trajectory_m": float(np.percentile(pl, 90))',
     [f"{UNIT}::test_descriptive_outputs_have_known_values"]),
    ("descriptives: stratum path contrast not clipped/imputed", "experiments/confirm/analyze.py",
     '"mean_dE_clipped_adverse": float(np.clip(dE, -B, B).mean()),',
     '"mean_dE_clipped_adverse": float(dE[~failed].mean()),',
     [f"{UNIT}::test_descriptive_outputs_have_known_values"]),
    ("descriptives: mirror-free detour sign reversed", "experiments/confirm/analyze.py",
     'diffs = [r[m][1] - r["B1"][1] for r in fr', 'diffs = [r["B1"][1] - r[m][1] for r in fr',
     [f"{UNIT}::test_descriptive_outputs_have_known_values"]),
    ("descriptives: wide-detour rate pooled differently (max instead of mean)", "experiments/confirm/analyze.py",
     '"wide_detour_rate": float(np.mean([a["wide"].mean() for a in ok]))',
     '"wide_detour_rate": float(np.mean([a["wide"].max() for a in ok]))',
     [f"{UNIT}::test_descriptive_outputs_have_known_values"]),
    ("determinism: metadata bytes not compared", "experiments/confirm/benchmark.py",
     '        ok_meta = line.encode() == stored_lines[i].rstrip("\\n").encode()', "        ok_meta = True",
     [f"{UNIT}::test_regeneration_check_compares_images_and_metadata_bytes"]),
    ("multiplicity: fixed sequence A -> B -> H2 -> H3 instead of the frozen graph", "experiments/confirm/analyze.py",
     '    rejected, level = L.graph_procedure(le, g["weights"], g["transitions"], alpha)',
     '    rejected, level = L.graph_procedure(le, {"A": 1.0}, {"A": {"B": 1.0}, "B": {"H2": 1.0}, "H2": {"H3": 1.0}},'
     ' alpha)',
     [f"{UNIT}::test_path_claim_does_not_depend_on_the_collision_claim",
      f"{UNIT}::test_safety_secondaries_do_not_depend_on_the_path_claim"]),
    ("multiplicity: NI tested at full alpha (spends alpha it does not have)", "experiments/confirm/analyze.py",
     "        lv = level[\"B\"]\n        le_ni", "        lv = alpha\n        le_ni",
     [f"{UNIT}::test_ni_is_nested_in_path_superiority"]),
]


def overlay(base):
    for d in LINKS:
        (base / d).symlink_to(REAL / d)
    for pkg in ("experiments/confirm", "experiments/heldout"):
        (base / pkg).mkdir(parents=True)
        for f in (REAL / pkg).glob("*.py"):
            shutil.copy(f, base / pkg / f.name)
    (base / "experiments/__init__.py").write_text((REAL / "experiments/__init__.py").read_text()
                                                  if (REAL / "experiments/__init__.py").exists() else "")


def run(base, tests):
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests], cwd=base,
                       capture_output=True, text=True)
    tail = [l for l in r.stdout.splitlines() if l.strip()][-1:]
    return r.returncode, tail[0] if tail else r.stderr[-300:]


def main():
    rows = []
    all_tests = sorted({t for *_, ts in MUTANTS for t in ts})
    with tempfile.TemporaryDirectory() as d:
        base = Path(d)
        overlay(base)
        code, tail = run(base, all_tests)
        rows.append({"mutant": "control (current code)", "tests": all_tests, "returncode": code, "summary": tail,
                     "expected": "pass", "ok": code == 0})
    for name, rel, old, new, tests in MUTANTS:
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            overlay(base)
            f = base / rel
            src = f.read_text()
            if src.count(old) != 1:
                rows.append({"mutant": name, "error": "mutation anchor not found exactly once", "ok": False})
                continue
            f.write_text(src.replace(old, new))
            code, tail = run(base, tests)
            rows.append({"mutant": name, "file": rel, "tests": tests, "returncode": code, "summary": tail,
                         "expected": "fail", "ok": code != 0})
        print(("OK  " if rows[-1]["ok"] else "BAD ") + name, "->", rows[-1].get("summary"), flush=True)
    out = REAL / "results/heldout/phase3_power_design/mutation_check.json"
    out.write_text(json.dumps({"all_ok": all(r["ok"] for r in rows), "rows": rows}, indent=1))
    print("control:", rows[0]["summary"], "| all ok:", all(r["ok"] for r in rows))


if __name__ == "__main__":
    main()

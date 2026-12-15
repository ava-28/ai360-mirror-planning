# Integrity audit of the planning records (PREPARED, NOT RUN on confirmatory data). Mandatory before the analysis.
#   python -m experiments.confirm.audit                 confirmatory: population from the frozen inputs
#   python -m experiments.confirm.audit --smoke <dir>   pipeline test on a benchmark output (held-out scenes)
# Checks, for the expected population derived from FROZEN inputs (not from the outputs):
#   confirm mode: the freeze chain verifies, and the selection is recomputed from the frozen metadata and must equal
#   the frozen scene list (unique, in seed order, within the frozen seed range, positions as designed);
#   exactly one record per expected scene and no other file; record scene/position/seed = frozen mapping; config
#   hash = manifest hash = hash recomputed from the frozen configuration; every method present with status ok/failed;
#   for ok methods: 16 trajectories, finite values, boolean collisions; path lengths and collisions RECOMPUTED from the
#   saved trajectories and the scene geometry; eligibility flags agree with the metadata.
# Writes audit.json with a BINDING block (mode, design/inputs/logits/manifest hashes, configuration hash, scene-list
# hash, exact record set) that the analysis recomputes and compares (review 5, finding 2). Review 6: the binding also
# holds the digest of the analysis populations (eligible and mirror-free positions, strata) derived from the frozen
# inputs; the analysis uses its own derivation, never the audit's lists, and refuses any disagreement.
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.confirm import core, launcher
from trajectory_planner import guidance as seg
from trajectory_planner import trajectory as tr

PATH_TOL = 1e-4        # metres; trajectories are stored as float32, metrics were computed in float64
CLEAR_TOL = 1e-4


def stratum(meta):
    if meta["mirror"] is None:
        return None
    return "floor" if meta["mirror"]["bottom_z"] == 0 else "raised"


def records_digest(names_hashes):
    return hashlib.sha256(json.dumps(sorted(names_hashes.items())).encode()).hexdigest()


def population_digest(pop):
    return hashlib.sha256(json.dumps(pop, sort_keys=True).encode()).hexdigest()


def check_population_lists(pop, positions, n_eligible=None, n_free=None):
    """Review 6, blocker 1: analysis populations must partition the frozen positions exactly, without duplicates."""
    el, fr = pop["eligible_positions"], pop["free_positions"]
    if len(set(el)) != len(el) or len(set(fr)) != len(fr) or set(el) & set(fr):
        raise SystemExit("analysis population contains duplicated or overlapping positions")
    if sorted(el + fr) != sorted(positions):
        raise SystemExit("analysis populations do not partition the frozen positions")
    if (n_eligible is not None and len(el) != n_eligible) or (n_free is not None and len(fr) != n_free):
        raise SystemExit("analysis population sizes differ from the design freeze")
    if sorted(pop["strata"]) != sorted(str(p) for p in positions):
        raise SystemExit("strata do not cover exactly the frozen positions")


def expected_binding(mode, out, n_scenes=None):
    """Everything the audit must be bound to, recomputed from frozen inputs (confirm) or the benchmark definition.
    Returns (binding, cfg, scenes_all, positions, meta, population); population = eligible positions, mirror-free
    positions and strata, all derived from the frozen inputs (never from an output or the audit file)."""
    root = launcher.ROOT
    out = Path(out)
    if mode == "confirm":
        from experiments.confirm import prepare
        design, inputs, lg = launcher.verify_freeze_chain(root)
        cfg, scenes_all, positions, meta, _ = launcher.load_config(argparse.Namespace(mode="confirm"))
        rows = prepare.read_rows(root / inputs["files"]["metadata"])
        sel = json.loads((root / inputs["files"]["selection"]).read_text())
        split_ids = (root / inputs["files"]["split"]).read_text().split()
        mirror, free_ids = prepare.validate_selection(rows, scenes_all, sel, design, split_ids)
        eligible = list(range(*sel["eligible_positions"]))
        free = list(range(*sel["free_positions"]))
        sizes = (design["n_mirror"], design["n_free"])
        fz = root / launcher.FREEZE_DIR
        hashes = {"design_sha256": launcher.sha(fz / "design.json"), "inputs_sha256": launcher.sha(fz / "inputs.json"),
                  "logits_record_sha256": launcher.sha(fz / "logits.json")}
    else:
        man = json.loads((out / "manifest.json").read_text())
        cfg, scenes_all, positions, meta, _ = launcher.load_config(
            argparse.Namespace(mode="benchmark", n_scenes=n_scenes or man["n_scenes"]))
        eligible, free = list(positions), []
        sizes = (None, 0)
        hashes = {"design_sha256": None, "inputs_sha256": None, "logits_record_sha256": None}
    cfg_hash, _ = launcher.config_hash(cfg, positions)
    pop = {"eligible_positions": eligible, "free_positions": free,
           "strata": {str(p): stratum(meta[scenes_all[p]]) for p in positions}}
    check_population_lists(pop, positions, *sizes)
    binding = dict(hashes, population_sha256=population_digest(pop), mode=mode, config_hash=cfg_hash, n_expected=len(positions), methods=cfg["methods"],
                   scenes_sha256=hashlib.sha256(json.dumps([scenes_all[p] for p in positions]).encode()).hexdigest(),
                   expected_records=sorted(launcher.record_path(out / "scenes", p, scenes_all[p]).name
                                           for p in positions))
    return binding, cfg, scenes_all, positions, meta, pop


def audit_record(path, pos, sid, cfg, cfg_hash, meta):
    errs, status = [], {}
    with np.load(path) as z:
        if str(z["config_hash"]) != cfg_hash:
            errs.append("config hash")
        if str(z["scene"]) != sid or int(z["position"]) != pos or int(z["seed"]) != pos:
            errs.append("scene/position/seed mapping")
        if bool(z["has_mirror"]) != (meta["mirror"] is not None) or bool(z["goal_blocked"]) != core.goal_blocked(meta):
            errs.append("eligibility flags disagree with metadata")
        for m in cfg["methods"]:
            st = str(z[f"{m}/status"]) if f"{m}/status" in z.files else "missing"
            status[m] = st
            if st == "failed":
                continue
            if st != "ok":
                errs.append(f"{m}: status {st}")
                continue
            tau, c, p = z[f"{m}/tau"], z[f"{m}/collided"], z[f"{m}/path_length"]
            if tau.shape[0] != cfg["samples"] or c.shape != (cfg["samples"],) or p.shape != (cfg["samples"],):
                errs.append(f"{m}: shapes")
                continue
            if c.dtype != bool or not np.all(np.isfinite(tau)) or not np.all(np.isfinite(p)):
                errs.append(f"{m}: non-boolean collisions or non-finite values")
                continue
            t64 = tau.astype(np.float64)
            if np.abs(tr.path_length(t64) - p).max() > PATH_TOL:
                errs.append(f"{m}: recomputed path length differs")
            if meta["mirror"] is not None:
                a, b = np.array(meta["mirror"]["floor_segment"])
                clr = seg.min_clearance(t64, a, b)
                c2 = clr < seg.ROBOT_RADIUS
                near = np.abs(clr - seg.ROBOT_RADIUS) < CLEAR_TOL      # float32 rounding at the boundary only
                if np.any((c2 != c) & ~near):
                    errs.append(f"{m}: recomputed collisions differ")
            elif c.any():
                errs.append(f"{m}: collision in a mirror-free scene")
    return errs, status


def audit(mode, out, n_scenes=None):
    out = Path(out)
    binding, cfg, scenes_all, positions, meta, pop = expected_binding(mode, out, n_scenes)
    eligible, free = pop["eligible_positions"], pop["free_positions"]
    errors = []
    for p in eligible:
        m = meta[scenes_all[p]]
        if m["mirror"] is None or core.goal_blocked(m):
            errors.append(f"position {p} is designated eligible but is not an eligible mirror scene")
    for p in free:
        if meta[scenes_all[p]]["mirror"] is not None:
            errors.append(f"position {p} is designated mirror-free but has a mirror")
    man_path = out / "manifest.json"
    man = json.loads(man_path.read_text())
    if man["config_hash"] != binding["config_hash"]:
        errors.append("manifest configuration hash differs from the frozen configuration")
    if man["positions"] != positions:
        errors.append("manifest positions differ from the frozen population")
    scene_dir = out / "scenes"
    expected = {launcher.record_path(scene_dir, p, scenes_all[p]).name: p for p in positions}
    present = {f.name for f in scene_dir.iterdir()}
    extra, missing = sorted(present - set(expected)), sorted(set(expected) - present)
    if extra:
        errors.append(f"{len(extra)} unexpected files in the record folder: {extra[:5]}")
    if missing:
        errors.append(f"{len(missing)} expected records missing: {missing[:5]}")
    hashes, fail_counts = {}, {m: 0 for m in cfg["methods"]}
    for name, p in sorted(expected.items(), key=lambda kv: kv[1]):
        f = scene_dir / name
        if not f.exists():
            continue
        e, st = audit_record(f, p, scenes_all[p], cfg, binding["config_hash"], meta[scenes_all[p]])
        errors += [f"{name}: {x}" for x in e]
        for m, s in st.items():
            fail_counts[m] += s == "failed"
        hashes[name] = launcher.sha(f)
    binding.update(manifest_sha256=launcher.sha(man_path), records_sha256=records_digest(hashes))
    return {"passed": not errors, "errors": errors[:200], "n_errors": len(errors), "binding": binding,
            "n_records": len(hashes), "eligible_positions": eligible, "free_positions": free,
            "strata": pop["strata"],
            "failed_methods_per_method": fail_counts, "record_sha256": hashes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", default=None)
    args = ap.parse_args()
    out = Path(args.smoke) if args.smoke else launcher.ROOT / "results/confirm/planning"
    res = audit("benchmark" if args.smoke else "confirm", out)
    dest = out / ("audit_smoke.json" if args.smoke else "audit.json")
    with open(dest, "x") as f:                      # never overwritten
        json.dump(res, f, indent=1)
    print("audit", "PASSED" if res["passed"] else f"FAILED ({res['n_errors']} errors)", "->", dest)
    if not res["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

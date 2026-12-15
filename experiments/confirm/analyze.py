# Pre-specified confirmatory analysis (PREPARED, NOT RUN on confirmatory data). Run once, after the integrity audit
# passed, on the frozen configuration. Decision rules: PREREGISTRATION_DRAFT.md section 9; failures: section 10;
# descriptive outputs: sections 2, 4, 9, 12.
#   python -m experiments.confirm.analyze                  (confirmatory; needs the freeze chain and a passed audit)
#   python -m experiments.confirm.analyze --smoke <dir>    (pipeline test on a benchmark output of held-out scenes;
#                                                           needs <dir>/audit_smoke.json; writes <dir>/smoke_analysis/)
# Analysis options come from the design freeze ("analysis" block), fixed before any confirmatory scene exists.
# Review 4: +B path imputation whenever either record failed; audited population; clipped descriptives; failure
# counts, tipping points, imputation sensitivity, complete cases, interaction identity.
# Review 5: the audit is accepted only if its binding (mode, freeze hashes, configuration hash, scene list, exact record
# set, manifest) equals the binding recomputed here from the frozen inputs; all promised descriptive outputs; a
# per-trajectory CSV; a repro record.
# Review 6 / revised design (PI, before review 7): the analysis populations (eligible and mirror-free positions,
# strata) are derived here from the frozen inputs and the audit's copies must equal them (blocker 1). Decisions:
# two separate primary questions, Part A (H1 collision superiority) and Part B (H1 clipped path superiority), plus
# safety secondaries H2 and H3, under the graphical procedure frozen in the design ("multiplicity").
import argparse
import csv
import gzip
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

from experiments.confirm.prepare import multiplicity_graph
from experiments.heldout import phase3_lib as L

ROOT = Path(__file__).resolve().parents[2]
CONTRASTS = {"H1": ("M2A@0.5", "B3A@0.5"), "H2": ("M2D@0.05", "B3D@0.05")}
DESCRIPTIVE_CONTRASTS = {"M2D_vs_M2A": ("M2D@0.05", "M2A@0.5"), "B3D_vs_B3A": ("B3D@0.05", "B3A@0.5")}
H3_ROLES = {"B3D@0.05": +1, "B3A@0.5": -1, "M2D@0.05": -1, "M2A@0.5": +1}   # I = (B3D - B3A) - (M2D - M2A)
DEFAULT = {"path_rule": "e", "margin_m": None, "path_bound_m": 5.0, "lams": list(L.BET_LAMS), "alpha": 0.025,
           "multiplicity": multiplicity_graph(0.8),       # smoke/benchmark default only; confirm: the design freeze
           "n_boot": 10000, "boot_seed": 20270101, "signflip_draws": 100000, "signflip_seed": 20270102}
BINDING_KEYS = ("mode", "design_sha256", "inputs_sha256", "logits_record_sha256", "config_hash", "n_expected",
                "methods", "scenes_sha256", "expected_records", "population_sha256")
POP_KEYS = ("eligible_positions", "free_positions", "strata")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- loading with binding verification
def load_audited(out, audit_name, mode, n_scenes=None):
    """Records of the audited population. Refuses unless the audit passed, its binding equals the binding recomputed
    from the frozen inputs for this mode, the record folder holds exactly the audited files, and every record still
    has its audited hash. Returns (records by position, methods, audit, population); the population is derived from
    the frozen inputs, and the audit's population fields must equal it exactly (review 6, blocker 1)."""
    from experiments.confirm import audit as A
    out = Path(out)
    aud = json.loads((out / audit_name).read_text())
    if not aud.get("passed"):
        raise SystemExit("integrity audit did not pass: the comparisons are unavailable (protocol section 10)")
    b = aud.get("binding") or {}
    expected, _, _, positions, _, pop = A.expected_binding(mode, out, n_scenes)
    bad = [k for k in BINDING_KEYS if b.get(k) != expected[k]]
    if bad:
        raise SystemExit(f"audit is not bound to this {mode} configuration (mismatch: {bad}); refusing to analyse")
    if sha(out / "manifest.json") != b.get("manifest_sha256"):
        raise SystemExit("manifest changed after the audit")
    present = sorted(f.name for f in (out / "scenes").iterdir())
    if present != expected["expected_records"] or sorted(aud["record_sha256"]) != present:
        raise SystemExit("record folder differs from the audited record set")
    if A.records_digest(aud["record_sha256"]) != b.get("records_sha256"):
        raise SystemExit("audit record list is inconsistent with its binding")
    diff = [k for k in POP_KEYS if aud.get(k) != pop[k]]
    if diff:
        raise SystemExit(f"audit population fields differ from the population derived from the frozen inputs: {diff}")
    methods = expected["methods"]
    recs = {}
    for name, h in aud["record_sha256"].items():
        f = out / "scenes" / name
        if sha(f) != h:
            raise SystemExit(f"{name} changed after the audit")
        with np.load(f) as z:
            pos = int(z["position"])
            if pos in recs:
                raise SystemExit(f"duplicate position {pos}")
            r = {"scene": str(z["scene"]), "position": pos, "arrays": {}}
            for m in methods:
                if str(z[f"{m}/status"]) == "ok":
                    a = {k: z[f"{m}/{k}"] for k in ("collided", "path_length", "wide", "clearance", "mode")}
                    a["lam_used"] = float(z[f"{m}/lam_used"])
                    a["n_cells"] = json.loads(str(z[f"{m}/info"])).get("n_cells", 0)
                    r["arrays"][m] = a
                    r[m] = (float(a["collided"].mean()), float(a["path_length"].mean()))
                else:
                    r[m] = None                       # terminal failure
                    r["arrays"][m] = None
            recs[pos] = r
    scene_ids = [r["scene"] for r in recs.values()]
    if len(set(scene_ids)) != len(scene_ids):
        raise SystemExit("duplicate scene identities")
    if sorted(recs) != sorted(positions):
        raise SystemExit("loaded records do not cover exactly the frozen positions")
    return recs, methods, aud, pop


# ---------------------------------------------------------------- per-scene differences with failures
def contrast(recs, a, b, bound, favourable=False):
    """d_C and d_E (A - B) per scene. Failed records are imputed AGAINST the hypothesis (default): collision failed A
    -> C_A = 1, failed B -> C_B = 0; path: d_E = +B if A or B (or both) failed (the worst value of the clipped
    difference; negative differences favour A). favourable=True gives the opposite imputation (sensitivity only)."""
    dC, dE, failed = [], [], []
    for r in recs:
        ra, rb = r[a], r[b]
        if favourable:
            ca = 0.0 if ra is None else ra[0]
            cb = 1.0 if rb is None else rb[0]
        else:
            ca = 1.0 if ra is None else ra[0]
            cb = 0.0 if rb is None else rb[0]
        dC.append(ca - cb)
        if ra is None or rb is None:
            failed.append(True)
            dE.append(-bound if favourable else bound)
        else:
            failed.append(False)
            dE.append(ra[1] - rb[1])
    return np.array(dC), np.array(dE), np.array(failed)


def interaction(recs, favourable=False):
    """I per scene; failed records imputed so that each pushes I down (against H3: I > 0), or up if favourable."""
    I = []
    for r in recs:
        val = 0.0
        for meth, sgn in H3_ROLES.items():
            if r[meth] is not None:
                c = r[meth][0]
            else:
                c = (0.0 if sgn > 0 else 1.0) if not favourable else (1.0 if sgn > 0 else 0.0)
            val += sgn * c
        I.append(val)
    return np.array(I)


# ---------------------------------------------------------------- decision tests
# Each hypothesis is tested by the exact bounded-mean e-test accepted in reviews 4-6 (unchanged). Its e-value E gives
# the valid p-value min(1, 1/E); the graphical procedure frozen in the design allocates the family-wise alpha.
def tipping_point(x, bound, mu0, level, lams):
    """For a rejection at local level `level`: the smallest number k of additional scenes whose value is set to the
    adverse bound (the k most favourable values first) that reverses the decision at that level. E decreases
    monotonically in each value, so bisection applies. None if not rejected."""
    if not L.bounded_mean_reject(x, bound, mu0, level, lams):
        return None
    order = np.argsort(x)
    lo, hi = 0, len(x)
    while lo < hi:
        k = (lo + hi) // 2
        y = x.copy()
        y[order[:k]] = bound
        if L.bounded_mean_reject(y, bound, mu0, level, lams):
            lo = k + 1
        else:
            hi = k
    return int(lo)


def describe(d, rng, n_boot, label):
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    bm = d[idx].mean(1)
    se = d.std(ddof=1) / np.sqrt(len(d))
    tq = stats.t.ppf(0.975, len(d) - 1)
    return {"quantity": label, "mean": float(d.mean()), "sd": float(d.std(ddof=1)), "n": int(len(d)),
            "ci95_bootstrap_whole_scene": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
            "ci95_t": [float(d.mean() - tq * se), float(d.mean() + tq * se)], "frac_zero": float(np.mean(d == 0)),
            "note": "descriptive; decisions use the e-tests only"}


def hypothesis_data(recs, cfg, favourable=False):
    """Per-scene test variables (negative = favourable), their bounds and null values."""
    B = cfg["path_bound_m"]
    dC1, dE1, f1 = contrast(recs, *CONTRASTS["H1"], B, favourable)
    dC2, _, f2 = contrast(recs, *CONTRASTS["H2"], B, favourable)
    I = interaction(recs, favourable)
    data = {"A": (dC1, 1.0, 0.0), "B": (np.clip(dE1, -B, B), B, 0.0), "H2": (dC2, 1.0, 0.0), "H3": (-I, 2.0, 0.0)}
    return data, dE1, f1, f2


LABELS = {"A": "Part A (primary): H1 collision superiority, M2A vs B3A at nominal lambda 1",
          "B": "Part B: H1 path superiority on the CLIPPED per-scene difference (not the ordinary mean)",
          "H2": "safety secondary: H2 collision superiority, M2D vs B3D",
          "H3": "safety secondary: H3 interaction I > 0 (collision)"}


def decide(recs, cfg, favourable=False):
    """Decisions under one imputation (adverse = the pre-registered analysis)."""
    lams, alpha, B = cfg["lams"], cfg["alpha"], cfg["path_bound_m"]
    data, dE1, f1, f2 = hypothesis_data(recs, cfg, favourable)
    le = {h: float(L.bounded_mean_log_evalue(x, b, mu0, lams)) for h, (x, b, mu0) in data.items()}
    g = cfg["multiplicity"]
    rejected, level = L.graph_procedure(le, g["weights"], g["transitions"], alpha)
    out = {"tests": {}}
    for h, (x, b, mu0) in data.items():
        lv = level[h]
        out["tests"][h] = {
            "label": LABELS[h], "reject": h in rejected, "log_e": le[h], "p_from_e": float(min(1.0, np.exp(-le[h]))),
            "initial_level": float(g["weights"].get(h, 0.0) * alpha),
            "local_level": lv, "local_level_note": "final level: the level at which it was rejected, or the level "
                                                    "finally available to it if not rejected (after all transfers)",
            "threshold_p": lv, "threshold_e": (float(1.0 / lv) if lv > 0 else None),
            "decision_rule": "reject iff E >= threshold_e (equivalently p = min(1, 1/E) <= threshold_p)",
            "upper_bound_at_local_level": L.bounded_mean_upper_bound(x, b, lv, lams) if lv > 0 else None,
            "tipping_point": tipping_point(x, b, mu0, lv, lams) if h in rejected else None,
            "bound_and_tipping_note": "per-hypothesis, at this hypothesis's final local level; not simultaneous "
                                      "confidence statements and not a rerun of the whole graph"}
    out["tests"]["B"].update({"estimand": f"mean of H1 path differences clipped at +-{B} m",
                              "n_clipped_observed": int(np.sum(np.abs(dE1[~f1]) > B))})
    m = cfg.get("margin_m")
    ni = None
    if m is not None:
        x = data["B"][0]
        lv = level["B"]
        le_ni = float(L.bounded_mean_log_evalue(x, B, m, lams))
        ni = bool(("B" in rejected) or (lv > 0 and le_ni >= np.log(1.0 / lv)))
        out["tests"]["B_NI"] = {"label": f"secondary: H1 clipped path non-inferiority at margin {m} m, tested at the "
                                         "level finally available to B (nested; implied by a superiority rejection)",
                                "reject": bool(ni), "log_e": le_ni, "level": lv}
    out["claims"] = {"A_collision_superiority": "A" in rejected,
                     "B_path_superiority_clipped": "B" in rejected,
                     "joint_safety_and_efficiency": "A" in rejected and "B" in rejected,
                     "H2_collision_superiority": "H2" in rejected, "H3_interaction": "H3" in rejected,
                     "B_NI_clipped": ni}
    out["n_failed_scenes"] = {"H1": int(f1.sum()), "H2": int(f2.sum())}
    return out


# ---------------------------------------------------------------- descriptive outputs (review 5, finding 6)
def method_summary(recs, m):
    ok = [r["arrays"][m] for r in recs if r["arrays"][m] is not None]
    if not ok:
        return {"n_scenes_ok": 0}
    pl = np.concatenate([a["path_length"] for a in ok])
    return {"n_scenes_ok": len(ok), "n_failed": len(recs) - len(ok),
            "collision_rate": float(np.mean([a["collided"].mean() for a in ok])),
            "path_mean_m": float(np.mean([a["path_length"].mean() for a in ok])),
            "path_p95_trajectory_m": float(np.percentile(pl, 95)),
            "path_p95_scene_mean_m": float(np.percentile([a["path_length"].mean() for a in ok], 95)),
            "wide_detour_rate": float(np.mean([a["wide"].mean() for a in ok])),
            "guidance_active_rate": float(np.mean([a["lam_used"] > 0 for a in ok]))}


def signflip_one_sided(d, draws, seed):
    """Monte Carlo sign-flip p-value for H0: symmetric about 0 vs mean < 0. Exact only under symmetry."""
    rng = np.random.default_rng(seed)
    obs = d.mean()
    cnt, done, chunk = 0, 0, 2000
    while done < draws:
        k = min(chunk, draws - done)
        s = rng.choice([-1.0, 1.0], size=(k, len(d)))
        cnt += int(np.sum((s * d).mean(1) <= obs))
        done += k
    return (cnt + 1) / (draws + 1)


def paired_t_one_sided(d, mu0=0.0):
    """One-sided paired t p-value for H0: mean >= mu0 vs mean < mu0. Asymptotic; no finite-sample guarantee."""
    se = d.std(ddof=1) / np.sqrt(len(d))
    if se == 0:
        return {"t": None, "p": None, "note": "zero variance"}
    t = (d.mean() - mu0) / se
    return {"t": float(t), "p": float(stats.t.cdf(t, len(d) - 1))}


def descriptives(recs_by_pos, eligible, free, strata, methods, cfg):
    elig = [recs_by_pos[p] for p in eligible]
    fr = [recs_by_pos[p] for p in free]
    B = cfg["path_bound_m"]
    out = {"methods_eligible": {m: method_summary(elig, m) for m in methods},
           "B1_reference": method_summary(elig, "B1") if "B1" in methods else None,
           "by_stratum": {}, "mirror_free": None, "sensitivity_tests": {}}
    for s in ("floor", "raised"):
        rs = [recs_by_pos[p] for p in eligible if strata[str(p)] == s]
        if not rs:
            continue
        blk = {"n": len(rs), "methods": {m: method_summary(rs, m) for m in methods}, "contrasts": {}}
        for h, (a, b) in CONTRASTS.items():
            dC, dE, failed = contrast(rs, a, b, B)
            blk["contrasts"][h] = {"mean_dC_adverse": float(dC.mean()),
                                   "mean_dE_clipped_adverse": float(np.clip(dE, -B, B).mean()),
                                   "mean_dE_unclipped_complete_case": float(dE[~failed].mean()) if (~failed).any()
                                   else None, "n_failed": int(failed.sum())}
        blk["contrasts"]["H3_mean_I_adverse"] = float(interaction(rs).mean())
        out["by_stratum"][s] = blk
    if fr:
        mf = {"n": len(fr), "methods": {}}
        for m in methods:
            s = method_summary(fr, m)
            if m != "B1" and "B1" in methods:
                diffs = [r[m][1] - r["B1"][1] for r in fr if r[m] is not None and r["B1"] is not None]
                s["mean_path_minus_B1_m"] = float(np.mean(diffs)) if diffs else None
                s["false_positive_guidance_rate"] = s.get("guidance_active_rate")
            mf["methods"][m] = s
        mf["note"] = ("mirror-free scenes: any active guidance is a detector false positive; path differences to B1 "
                      "measure the resulting detours (descriptive)")
        out["mirror_free"] = mf
    rng = np.random.default_rng(cfg["boot_seed"] + 1)
    out["other_contrasts"] = {}
    for name, (a, b) in DESCRIPTIVE_CONTRASTS.items():
        if a in methods and b in methods:
            dC, dE, failed = contrast(elig, a, b, B)
            cc = ~failed
            out["other_contrasts"][name] = {
                "collision_complete_case": describe(dC[cc], rng, 2000, f"{a} - {b} collision, complete cases")
                if cc.sum() > 1 else None,
                "path_ordinary_complete_case": describe(dE[cc], rng, 2000, f"{a} - {b} ordinary path, complete cases")
                if cc.sum() > 1 else None, "n_failed": int(failed.sum())}
    out["path_difference_distribution"] = {}
    for h, (a, b) in CONTRASTS.items():
        _, dE, failed = contrast(elig, a, b, B)
        d = dE[~failed]
        if len(d):
            out["path_difference_distribution"][h] = {
                "quantiles_m": {q: float(np.quantile(d, q)) for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)},
                "max_abs_m": float(np.abs(d).max()), "n_beyond_bound": int(np.sum(np.abs(d) > B)), "n": int(len(d)),
                "note": "per-scene ordinary path differences, complete cases; descriptive"}
    for h, (a, b) in CONTRASTS.items():
        dC, dE, failed = contrast(elig, a, b, B)
        cc = ~failed
        out["sensitivity_tests"][h] = {
            "collision_signflip_p": signflip_one_sided(dC[cc], cfg["signflip_draws"], cfg["signflip_seed"])
            if cc.sum() > 1 else None,
            "collision_paired_t": paired_t_one_sided(dC[cc]) if cc.sum() > 1 else None,
            "path_unclipped_paired_t_superiority": paired_t_one_sided(dE[cc]) if cc.sum() > 1 else None,
            "n_complete": int(cc.sum()),
            "label": ("SENSITIVITY ONLY, not decisive, complete cases: the sign-flip test is exact only under symmetry "
                      "of the scene differences; the paired t tests are asymptotic without a finite-sample guarantee; "
                      "the unclipped path t concerns the ordinary mean and is not a confirmatory claim")}
    return out


def write_per_trajectory(recs_by_pos, methods, dest):
    """One row per scene x method x trajectory (failed methods: one row with status failed). Exclusive create."""
    with gzip.open(dest, "xt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["position", "scene", "method", "status", "trajectory", "collided", "clearance_m",
                    "path_length_m", "mode", "wide", "lam_used"])
        for p in sorted(recs_by_pos):
            r = recs_by_pos[p]
            for m in methods:
                a = r["arrays"][m]
                if a is None:
                    w.writerow([p, r["scene"], m, "failed", "", "", "", "", "", "", ""])
                    continue
                for k in range(len(a["collided"])):
                    w.writerow([p, r["scene"], m, "ok", k, int(a["collided"][k]), f"{a['clearance'][k]:.6f}",
                                f"{a['path_length'][k]:.6f}", int(a["mode"][k]), int(a["wide"][k]), a["lam_used"]])


# ---------------------------------------------------------------- analysis
def analyze(recs, methods, cfg, aud=None):
    """Decision analysis on the eligible records (list of dicts method -> (C, P) or None)."""
    rng = np.random.default_rng(cfg["boot_seed"])
    B = cfg["path_bound_m"]
    res = {"config": cfg, "n_scenes": len(recs),
           "failed_records_per_method": {m: int(sum(r[m] is None for r in recs)) for m in methods}}
    res.update(decide(recs, cfg))
    res["claims_note"] = ("each claim is a confirmatory conclusion at family-wise level alpha (strong control by the "
                          "graphical procedure); the joint claim requires both A and B to be rejected")
    for h, (a, b) in CONTRASTS.items():
        dC, dE, failed = contrast(recs, a, b, B)
        res[h] = {"n_failed_scenes": int(failed.sum()),
                  "describe_C": describe(dC, rng, cfg["n_boot"], "collision difference, adverse imputation"),
                  "describe_E_clipped": describe(np.clip(dE, -B, B), rng, cfg["n_boot"],
                                                 f"clipped path difference (Part B estimand for H1), +-{B} m, "
                                                 "adverse imputation")}
        ok = ~failed
        res[h]["describe_E_ordinary_complete_case"] = (
            describe(dE[ok], rng, cfg["n_boot"], "ordinary (unclipped) path difference, complete cases; descriptive "
                     "only: no inferential claim about the ordinary mean") if ok.sum() > 1 else None)
    res["H3"] = {"describe_I": describe(interaction(recs), rng, cfg["n_boot"], "interaction I, adverse imputation")}
    fav = decide(recs, cfg, favourable=True)["claims"]
    res["sensitivity"] = {"claims_favourable_imputation": fav,
                          "imputation_sensitive": {k: fav[k] != res["claims"][k] for k in fav}}
    cc = [r for r in recs if all(r[x] is not None for x in methods)]
    res["sensitivity"]["complete_case_n"] = len(cc)
    if len(cc) > 1:
        res["sensitivity"]["claims_complete_case"] = decide(cc, cfg)["claims"]
        d1, _, _ = contrast(cc, *CONTRASTS["H1"], B)
        d2, _, _ = contrast(cc, *CONTRASTS["H2"], B)
        Icc = interaction(cc)
        res["sensitivity"]["interaction_identity_common_set"] = {
            "mean_I": float(Icc.mean()), "mean_dC_H1_minus_dC_H2": float((d1 - d2).mean()),
            "max_abs_difference": float(np.abs(Icc - (d1 - d2)).max())}
    res["interpretation"] = (
        "Part B concerns the mean of per-scene H1 path differences clipped at +-B. A rejection establishes that this "
        "clipped mean is below 0 (and, if a margin is set, the NI claim concerns the same clipped mean). It does not "
        "establish anything about the ordinary mean: an unobserved tail of per-scene differences beyond B can make the "
        "ordinary mean differ in sign, and observing no clipped scenes in the sample does not exclude such a tail. "
        "Ordinary path differences are reported descriptively only.")
    if aud is not None:
        res["audit"] = {"binding": aud["binding"], "n_records": aud["n_records"],
                        "failed_methods_per_method": aud["failed_methods_per_method"]}
    return res


def run_all(out, audit_name, mode, cfg, dest_dir, n_scenes=None):
    recs_by_pos, methods, aud, pop = load_audited(out, audit_name, mode, n_scenes)
    eligible = pop["eligible_positions"]                 # derived from the frozen inputs (review 6, blocker 1)
    res = analyze([recs_by_pos[p] for p in eligible], methods, cfg, aud)
    res["descriptives"] = descriptives(recs_by_pos, eligible, pop["free_positions"], pop["strata"], methods, cfg)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    with open(dest_dir / "analysis.json", "x") as f:
        json.dump(res, f, indent=1)
    write_per_trajectory(recs_by_pos, methods, dest_dir / "per_trajectory.csv.gz")
    rep = {"generated": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "command": " ".join(sys.argv), "python": sys.version,
           "numpy": np.__version__, "platform": platform.platform(), "audit_binding": aud["binding"],
           "audit_sha256": sha(Path(out) / audit_name), "analysis_code_sha256": sha(__file__),
           "outputs_sha256": {n: sha(dest_dir / n) for n in ("analysis.json", "per_trajectory.csv.gz")}}
    with open(dest_dir / "repro.json", "x") as f:
        json.dump(rep, f, indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", default=None, help="benchmark output folder (held-out scenes) for a pipeline test")
    args = ap.parse_args()
    if args.smoke:
        d = Path(args.smoke)
        res = run_all(d, "audit_smoke.json", "benchmark", dict(DEFAULT), d / "smoke_analysis")
        print(json.dumps(res["claims"]), "n =", res["n_scenes"])
        return
    from experiments.confirm.launcher import verify_freeze_chain
    design, _, _ = verify_freeze_chain(ROOT)
    dest = ROOT / "results/confirm/analysis"
    if dest.exists():
        raise SystemExit(f"{dest} exists: the confirmatory analysis is run once")
    cfg = dict(DEFAULT, **design["analysis"])
    res = run_all(ROOT / "results/confirm/planning", "audit.json", "confirm", cfg, dest)
    print(json.dumps(res["claims"]))


if __name__ == "__main__":
    main()

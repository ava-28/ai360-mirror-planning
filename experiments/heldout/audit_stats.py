# Phase 1 statistical audit of the held-out evaluation. Reads finished runs only: no simulation, no new test.
#   python -m experiments.heldout.audit_stats      -> results/heldout/audit/{audit.json, audit.md}
# 1. integrity and pairing of the raw data, recomputing collisions and path lengths from the saved trajectories
# 2. reproduction of the reported aggregates (results/heldout/configs.csv)
# 3. why the two pre-registered comparisons were unavailable: the original bootstrap replicates are regenerated with
#    the same seed and construction as analyze_heldout.py, and each unavailable replicate is classified
# 4. dependence between the 16 trajectories of a scene
# 5. descriptive Pareto dominance of binary operating points by probabilistic ones (measured points only)
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.U1.u1_config import stratum
from trajectory_planner import guidance as seg_cost
from trajectory_planner import trajectory as tr

OUT = Path("results/heldout")
AUD = OUT / "audit"
AUD.mkdir(exist_ok=True)
frozen = json.loads(Path("results/heldout_freeze/frozen.json").read_text())
LAMS = frozen["lambda_grid"]
METHODS = ["M2D@0.05", "B3D@0.05", "B3A@0.5", "M2A@0.5"]
CONDS = ["noise_0.05", "blur_2", "clean"]
N_BOOT, E_STAR = 2000, 0.25
scenes = Path("results/heldout_freeze/scenes.txt").read_text().split()
meta = {json.loads(l)["scene_id"]: json.loads(l) for l in open("data/metadata/test.jsonl")}
strat = np.array([stratum(meta[s]) for s in scenes])
n = len(scenes)
report = {}


def run_dir(cond, method, lam):
    return OUT / "runs" / cond / method.replace("@", "_pi") / f"lam{lam:g}_steps500"


runs = [("none", "B1", 0.0)] + [("none", "B0", l) for l in LAMS] + [(c, m, l) for c in CONDS for m in METHODS for l in LAMS]
data = {}

# ---------------------------------------------------------------- 1. integrity and pairing
checks = []
for r in runs:
    d = run_dir(*r)
    df = pd.read_csv(d / "per_trajectory.csv")
    npz = np.load(d / "trajectories.npz")
    c = {"run": "/".join(map(str, r)), "rows": len(df), "rows_expected": n * 16,
         "same_scene_set": set(df.scene) == set(scenes),
         "traj_0_to_15": bool((df.groupby("scene").traj.apply(lambda t: sorted(t) == list(range(16)))).all())}
    seed = df.groupby("scene").seed.first().reindex(scenes).to_numpy()
    c["seed_is_scene_position"] = bool((seed == np.arange(n)).all())
    c["one_seed_per_scene"] = bool((df.groupby("scene").seed.nunique() == 1).all())
    gb = df.groupby("scene").goal_blocked.first().reindex(scenes).to_numpy(bool)
    c["goal_blocked_matches_metadata"] = True        # filled below against B1
    # recompute path length and collision from the saved trajectories
    df = df.set_index(["scene", "traj"]).sort_index()
    pl_err, coll_mismatch, n_mirror_traj = 0.0, 0, 0
    for s in scenes:
        tau = npz[f"{s}/{r[1]}"].astype(float)
        pl = tr.path_length(tau)
        pl_err = max(pl_err, float(np.abs(pl - df.loc[s].path_length.to_numpy()).max()))
        m = meta[s]["mirror"]
        if m is not None:
            a, b = np.array(m["floor_segment"])
            col = seg_cost.min_clearance(tau, a, b) < seg_cost.ROBOT_RADIUS
            coll_mismatch += int((col != df.loc[s].collided.to_numpy().astype(bool)).sum())
            n_mirror_traj += 16
    c["max_path_length_error_m"] = pl_err
    c["collision_mismatches"] = coll_mismatch
    c["mirror_trajectories"] = n_mirror_traj
    data[r] = {"df": df.reset_index(), "npz": npz, "goal_blocked": gb}
    checks.append(c)

b1 = data[("none", "B1", 0.0)]
for c, r in zip(checks, runs):
    c["goal_blocked_matches_metadata"] = bool((data[r]["goal_blocked"] == b1["goal_blocked"]).all())

# scenes where a guided run had no supported cells must reproduce B1 exactly (same x_1 and noise)
same_as_b1 = []
for r in runs[4:]:
    cols = pd.read_csv(run_dir(*r) / "columns.csv").set_index("scene")
    empty = [s for s in scenes if cols.loc[s, "n_cells"] == 0]
    eq = sum(np.array_equal(data[r]["npz"][f"{s}/{r[1]}"], b1["npz"][f"{s}/B1"]) for s in empty)
    same_as_b1.append({"run": "/".join(map(str, r)), "scenes_without_cells": len(empty), "identical_to_B1": eq})
report["integrity"] = checks
report["unguided_scenes_identical_to_B1"] = same_as_b1
logs = list((OUT / "runs").rglob("*.log"))
report["logs_with_error_words"] = [str(p) for p in logs if any(w in p.read_text() for w in ["Traceback", "Error", "FAILED"])]


# ---------------------------------------------------------------- 2. reproduce the aggregates
def per_scene(r):
    df = data[r]["df"]
    piv = lambda col: df.pivot(index="scene", columns="traj", values=col).reindex(scenes).to_numpy(float)
    return piv("collided"), piv("path_length"), piv("wide_detour")


elig = (strat != "free") & ~b1["goal_blocked"]
groups = {"floor": np.where(elig & (strat == "floor"))[0], "raised": np.where(elig & (strat == "raised"))[0],
          "free": np.where(strat == "free")[0]}
rng = np.random.default_rng(20261211)                      # same seed and draw order as analyze_heldout.py
reps = {g: np.vstack([idx] + [rng.choice(idx, len(idx)) for _ in range(N_BOOT)]) for g, idx in groups.items()}
n_mirror = len(groups["floor"]) + len(groups["raised"])
W = np.zeros((N_BOOT + 1, n))
for g in ["floor", "raised"]:
    for b in range(N_BOOT + 1):
        np.add.at(W[b], reps[g][b], (len(groups[g]) / n_mirror) / len(reps[g][b]))

coll_b1, pl_b1, wd_b1 = per_scene(("none", "B1", 0.0))
agg, recomputed = {}, []
for r in runs[1:]:
    coll, pl, wd = per_scene(r)
    C = W @ np.nan_to_num(coll.mean(1))
    E = W @ (pl - pl_b1).mean(1)
    agg[r] = (E, C)
    recomputed.append({"condition": r[0], "method": r[1], "lam": r[2], "C": C[0], "E": E[0]})
cb1 = W @ np.nan_to_num(coll_b1.mean(1))
rec = pd.DataFrame(recomputed)
old = pd.read_csv(OUT / "configs.csv")
m = rec.merge(old, on=["condition", "method", "lam"], suffixes=("", "_reported"))
report["reproduction"] = {"configs": len(m), "max_abs_diff_C": float((m.C - m.C_reported).abs().max()),
                          "max_abs_diff_E": float((m.E - m.E_reported).abs().max()), "B1_C": float(cb1[0])}


# ---------------------------------------------------------------- 3. why the primary comparisons were unavailable
def points(cond, method, b):
    E = [0.0] + [agg[(cond, method, l)][0][b] for l in LAMS]
    C = [cb1[b]] + [agg[(cond, method, l)][1][b] for l in LAMS]
    return np.array(E), np.array(C)


def front(E, C):
    keep, best = [], np.inf
    for i in np.argsort(E, kind="stable"):
        if C[i] < best:
            keep.append(i)
            best = C[i]
    return E[keep], C[keep]


def diagnose(cond, method):
    """per replicate: is 0.25 m reachable on the front, and if not, why"""
    out = {"lambda2_E_below": 0, "lambda2_dominated": 0, "unavailable": 0}
    e2 = []
    for b in range(1, N_BOOT + 1):
        E, C = points(cond, method, b)
        fe, _ = front(E, C)
        e2.append(E[-1])
        if fe.max() < E_STAR:
            out["unavailable"] += 1
            if E[-1] < E_STAR:
                out["lambda2_E_below"] += 1          # even the largest measured lambda stays below 0.25 m
            else:
                out["lambda2_dominated"] += 1        # lambda 2 reaches 0.25 m but is not on the front
    E0, C0 = points(cond, method, 0)
    out["point_estimate_E_by_lambda"] = [round(float(x), 4) for x in E0[1:]]
    out["point_estimate_C_by_lambda"] = [round(float(x), 4) for x in C0[1:]]
    out["bootstrap_E_lambda2_pct"] = {p: round(float(np.percentile(e2, p)), 4) for p in [2.5, 5, 50, 95, 97.5]}
    return out


diag = {}
for cond in CONDS:
    for method in METHODS:
        diag[f"{cond}/{method}"] = diagnose(cond, method)
pairs = [("H1", "noise_0.05", "M2D@0.05", "B3D@0.05"), ("H2", "noise_0.05", "M2D@0.05", "B3A@0.5")]
prim = {}
for pid, cond, A, B in pairs:
    either = 0
    for b in range(1, N_BOOT + 1):
        fa, _ = front(*points(cond, A, b))
        fb, _ = front(*points(cond, B, b))
        either += (fa.max() < E_STAR) or (fb.max() < E_STAR)
    share = 1 - either / N_BOOT
    prim[pid] = {"available_share": share, "mc_se": float(np.sqrt(share * (1 - share) / N_BOOT))}
report["unavailability"] = {"primary": prim, "by_method": diag}

# ---------------------------------------------------------------- 4. dependence within scenes
dep = []
for r in runs[4:]:
    coll, _, _ = per_scene(r)
    x = coll[elig]
    k = x.sum(1)
    p = x.mean()
    msb = 16 * ((x.mean(1) - p) ** 2).sum() / (len(x) - 1)
    msw = ((x - x.mean(1, keepdims=True)) ** 2).sum() / (len(x) * 15)
    icc = (msb - msw) / (msb + 15 * msw) if msb + 15 * msw > 0 else np.nan
    dep.append({"run": "/".join(map(str, r)), "all_or_nothing_share": float(((k == 0) | (k == 16)).mean()),
                "icc": float(icc), "design_effect": float(1 + 15 * icc)})
dep = pd.DataFrame(dep)
report["dependence"] = {"median_all_or_nothing": float(dep.all_or_nothing_share.median()),
                        "median_icc": float(dep.icc.median()), "median_design_effect": float(dep.design_effect.median()),
                        "eligible_scenes": int(elig.sum())}

# ---------------------------------------------------------------- 5. descriptive Pareto dominance
dom = []
for cond in CONDS:
    for bm in ["B3A@0.5", "B3D@0.05"]:
        for bl in LAMS:
            Eb, Cb = agg[(cond, bm, bl)][0][0], agg[(cond, bm, bl)][1][0]
            by = [f"{pm} lambda {pl:g}" for pm in ["M2A@0.5", "M2D@0.05"] for pl in LAMS
                  if agg[(cond, pm, pl)][0][0] <= Eb and agg[(cond, pm, pl)][1][0] <= Cb
                  and (agg[(cond, pm, pl)][0][0] < Eb or agg[(cond, pm, pl)][1][0] < Cb)]
            dom.append({"condition": cond, "binary": f"{bm} lambda {bl:g}", "C": round(float(Cb), 4),
                        "E": round(float(Eb), 4), "dominated_by": by})
report["dominance"] = dom

# discordant scenes for the pairs a paired analysis would use (feasibility only, no test)
disc = []
for cond in CONDS:
    for A, B in [("M2A@0.5", "B3A@0.5"), ("M2D@0.05", "B3D@0.05"), ("M2D@0.05", "M2A@0.5"), ("B3D@0.05", "B3A@0.5")]:
        for l in LAMS:
            ca = per_scene((cond, A, l))[0][elig].mean(1)
            cb = per_scene((cond, B, l))[0][elig].mean(1)
            disc.append({"condition": cond, "pair": f"{A} vs {B}", "lam": l, "scenes_differing": int((ca != cb).sum()),
                         "A_better": int((ca < cb).sum()), "B_better": int((ca > cb).sum())})
report["discordant_scenes"] = disc

(AUD / "audit.json").write_text(json.dumps(report, indent=1, default=str))
lines = ["# Held-out statistical audit (Phase 1, read-only)", "",
         f"Runs checked: {len(runs)}. Reproduction of configs.csv: max |dC| {report['reproduction']['max_abs_diff_C']:.2e}, "
         f"max |dE| {report['reproduction']['max_abs_diff_E']:.2e}.", "", "## Integrity", "",
         "| run | rows ok | scenes ok | seeds = position | goal-blocked consistent | max path-length error (m) | collision mismatches |",
         "|---|---|---|---|---|---|---|"]
for c in checks:
    lines.append(f"| {c['run']} | {c['rows'] == c['rows_expected']} | {c['same_scene_set'] and c['traj_0_to_15']} | "
                 f"{c['seed_is_scene_position'] and c['one_seed_per_scene']} | {c['goal_blocked_matches_metadata']} | "
                 f"{c['max_path_length_error_m']:.1e} | {c['collision_mismatches']} / {c['mirror_trajectories']} |")
lines += ["", "## Unavailability", "", "| comparison | available share | Monte Carlo s.e. |", "|---|---|---|"]
for k, v in prim.items():
    lines.append(f"| {k} | {v['available_share']:.3f} | {v['mc_se']:.4f} |")
lines += ["", "| condition / method | E at lambda 0.5, 1, 2 | C at lambda 0.5, 1, 2 | replicates unavailable | of which lambda 2 below 0.25 m | of which lambda 2 dominated | bootstrap E(lambda 2) 2.5/50/97.5 pct |",
          "|---|---|---|---|---|---|---|"]
for k, v in diag.items():
    p = v["bootstrap_E_lambda2_pct"]
    lines.append(f"| {k} | {v['point_estimate_E_by_lambda']} | {v['point_estimate_C_by_lambda']} | {v['unavailable']} | "
                 f"{v['lambda2_E_below']} | {v['lambda2_dominated']} | {p[2.5]} / {p[50]} / {p[97.5]} |")
lines += ["", "## Dependence within scenes", "", json.dumps(report["dependence"]), "", "## Descriptive dominance", "",
          "| condition | binary point | C | E (m) | dominated by (measured probabilistic points) |", "|---|---|---|---|---|"]
for d in dom:
    lines.append(f"| {d['condition']} | {d['binary']} | {d['C']} | {d['E']} | {', '.join(d['dominated_by']) or 'none'} |")
lines += ["", "## Scenes that differ between paired methods (eligible mirror scenes)", "",
          "| condition | pair | lambda | scenes differing | A better | B better |", "|---|---|---|---|---|---|"]
for d in disc:
    lines.append(f"| {d['condition']} | {d['pair']} | {d['lam']:g} | {d['scenes_differing']} | {d['A_better']} | {d['B_better']} |")
(AUD / "audit.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines[:3]))
print("unguided identical to B1:", sum(x["identical_to_B1"] for x in same_as_b1), "/", sum(x["scenes_without_cells"] for x in same_as_b1))
print("logs with error words:", report["logs_with_error_words"])

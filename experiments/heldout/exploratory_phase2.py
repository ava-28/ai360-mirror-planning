# Phase 2: post hoc, exploratory analysis of the held-out runs, as written in
# results/heldout/exploratory_phase2/SPEC.md before this script was run. Reads finished runs only.
#   python -m experiments.heldout.exploratory_phase2
# Writes results/heldout/exploratory_phase2/{results.json, report.md, repro.json, *.csv, figures/*.png}.
# Refuses to run twice.
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.U1.u1_config import stratum

OUT = Path("results/heldout")
P2 = OUT / "exploratory_phase2"
FIG = P2 / "figures"
if (P2 / "results.json").exists():
    raise SystemExit("Phase 2 results exist; they are never overwritten")
FIG.mkdir(parents=True, exist_ok=True)

B, SEED_BOOT, SEED_FLIP = 10000, 20261212, 20261213
LAMS = [0.5, 1, 2]
CONDS = ["noise_0.05", "blur_2", "clean"]
PAIRS = [("M2A@0.5", "B3A@0.5"), ("M2D@0.05", "B3D@0.05"), ("M2D@0.05", "M2A@0.5"), ("B3D@0.05", "B3A@0.5")]
PROB, BIN = ["M2A@0.5", "M2D@0.05"], ["B3A@0.5", "B3D@0.05"]
COLORS = {"B3A@0.5": "#000000", "M2A@0.5": "#0072B2", "B3D@0.05": "#D55E00", "M2D@0.05": "#009E73"}


def sha(path):
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def run_dir(cond, method, lam):
    return OUT / "runs" / cond / method.replace("@", "_pi") / f"lam{lam:g}_steps500"


scenes = Path("results/heldout_freeze/scenes.txt").read_text().split()
meta = {json.loads(l)["scene_id"]: json.loads(l) for l in open("data/metadata/test.jsonl")}
strat = np.array([stratum(meta[s]) for s in scenes])


def table(cond, method, lam):
    df = pd.read_csv(run_dir(cond, method, lam) / "per_trajectory.csv")
    piv = lambda col: df.pivot(index="scene", columns="traj", values=col).reindex(scenes).to_numpy(float)
    return piv("collided"), piv("path_length"), df.groupby("scene").goal_blocked.first().reindex(scenes).to_numpy(bool)


_, pl_b1, blocked = table("none", "B1", 0.0)
elig = (strat != "free") & ~blocked
floor = np.where(elig & (strat == "floor"))[0]
raised = np.where(elig & (strat == "raised"))[0]
keep = np.concatenate([floor, raised])                  # eligible scenes, floor first
nf, nr = len(floor), len(raised)
ne = nf + nr

# per scene (eligible only): collision rate and extra path, for every run
x = {}
for cond in CONDS:
    for m in PROB + BIN:
        for l in LAMS:
            coll, pl, _ = table(cond, m, l)
            x[(cond, m, l, "C")] = coll[keep].mean(1)
            x[(cond, m, l, "E")] = (pl[keep] - pl_b1[keep]).mean(1)

# bootstrap indices: floor block then raised block, one draw each, shared by everything below.
# Stratum weights stay at nf/ne and nr/ne (the original weights), so each sampled scene weighs 1/ne.
rng = np.random.default_rng(SEED_BOOT)
R = np.hstack([rng.integers(0, nf, size=(B, nf)), nf + rng.integers(0, nr, size=(B, nr))])
boot = {k: v[R].mean(1) for k, v in x.items()}
est = {k: v.mean() for k, v in x.items()}
signs = np.random.default_rng(SEED_FLIP).choice([-1.0, 1.0], size=(B, ne))

# point estimates must reproduce results/heldout/configs.csv
cfg = pd.read_csv(OUT / "configs.csv")
diffs = []
for _, r in cfg[cfg.condition.isin(CONDS)].iterrows():
    diffs += [abs(est[(r.condition, r.method, r.lam, "C")] - r.C), abs(est[(r.condition, r.method, r.lam, "E")] - r.E)]
repro_max = float(max(diffs))
assert repro_max < 1e-12, repro_max


def flip_p(d):
    t = d.mean()
    tstar = signs @ d / ne
    two = (1 + np.sum(np.abs(tstar) >= abs(t) - 1e-12)) / (B + 1)
    less = (1 + np.sum(tstar <= t + 1e-12)) / (B + 1)
    return float(two), float(less)


def holm(ps):
    ps = np.asarray(ps, float)
    order, adj, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i])
        adj[i] = min(1.0, run)
    return adj


# ---------------------------------------------------------------- 1. fixed family of 24 tests, lambda = 1
fam = []
for A, Bm in PAIRS:
    for cond in CONDS:
        for ep in ["C", "E"]:
            a, b = x[(cond, A, 1, ep)], x[(cond, Bm, 1, ep)]
            d = a - b
            db = boot[(cond, A, 1, ep)] - boot[(cond, Bm, 1, ep)]
            rel = db / boot[(cond, Bm, 1, ep)]
            p2, p1 = flip_p(d)
            fam.append({"A": A, "B": Bm, "condition": cond, "endpoint": "collision rate" if ep == "C" else "extra path (m)",
                        "ep": ep, "mean_A": a.mean(), "mean_B": b.mean(), "diff": d.mean(), "se": db.std(ddof=1),
                        "ci_lo": np.percentile(db, 2.5), "ci_hi": np.percentile(db, 97.5),
                        "rel_diff": d.mean() / b.mean(), "rel_ci_lo": np.percentile(rel, 2.5), "rel_ci_hi": np.percentile(rel, 97.5),
                        "scenes_favour_A": int((d < 0).sum()), "scenes_favour_B": int((d > 0).sum()), "ties": int((d == 0).sum()),
                        "p_signflip": p2, "p_one_sided_A_lower": p1})
for f, h in zip(fam, holm([f["p_signflip"] for f in fam])):
    f["p_holm"] = float(h)
fam_df = pd.DataFrame(fam)
fam_df.to_csv(P2 / "family.csv", index=False)

# ---------------------------------------------------------------- 2. joint safety and efficiency
joint = []
for A, Bm in PAIRS[:2]:
    for cond in CONDS:
        dc = boot[(cond, A, 1, "C")] - boot[(cond, Bm, 1, "C")]
        de = boot[(cond, A, 1, "E")] - boot[(cond, Bm, 1, "E")]
        fc = next(f for f in fam if f["A"] == A and f["B"] == Bm and f["condition"] == cond and f["ep"] == "C")
        fe = next(f for f in fam if f["A"] == A and f["B"] == Bm and f["condition"] == cond and f["ep"] == "E")
        joint.append({"A": A, "B": Bm, "condition": cond, "dC": fc["diff"], "dE": fe["diff"],
                      "frac_both_negative": float(np.mean((dc < 0) & (de < 0))),
                      "frac_fewer_coll_longer": float(np.mean((dc < 0) & (de >= 0))),
                      "frac_more_coll_shorter": float(np.mean((dc >= 0) & (de < 0))),
                      "frac_more_coll_longer": float(np.mean((dc >= 0) & (de >= 0))),
                      "p_C_one_sided": fc["p_one_sided_A_lower"], "p_E_one_sided": fe["p_one_sided_A_lower"],
                      "p_IUT": max(fc["p_one_sided_A_lower"], fe["p_one_sided_A_lower"])})
for j, h in zip(joint, holm([j["p_IUT"] for j in joint])):
    j["p_IUT_holm"] = float(h)
joint_df = pd.DataFrame(joint)
joint_df.to_csv(P2 / "joint.csv", index=False)


# ---------------------------------------------------------------- 3. Pareto dominance uncertainty (measured points only)
def dominated(Eb, Cb, cond, src):
    out = np.zeros_like(Eb, dtype=bool)
    for pm in PROB:
        for pl in LAMS:
            Ep, Cp = src[(cond, pm, pl, "E")], src[(cond, pm, pl, "C")]
            out |= (Ep <= Eb) & (Cp <= Cb) & ((Ep < Eb) | (Cp < Cb))
    return out


dom, total = [], np.zeros(B, int)
for cond in CONDS:
    for bm in BIN:
        for bl in LAMS:
            d0 = bool(dominated(np.array(est[(cond, bm, bl, "E")]), np.array(est[(cond, bm, bl, "C")]), cond, est))
            db = dominated(boot[(cond, bm, bl, "E")], boot[(cond, bm, bl, "C")], cond, boot)
            total += db
            dom.append({"condition": cond, "binary": bm, "lam": bl, "C": est[(cond, bm, bl, "C")], "E": est[(cond, bm, bl, "E")],
                        "descriptive_dominated": d0, "bootstrap_frequency": float(db.mean())})
dom_df = pd.DataFrame(dom)
dom_df.to_csv(P2 / "dominance.csv", index=False)
dist = pd.Series(total).value_counts().sort_index()
dist.rename("replicates").to_csv(P2 / "dominance_total_distribution.csv", index_label="points_dominated")

results = {"label": "post hoc, exploratory", "spec": str(P2 / "SPEC.md"), "bootstrap": {"replicates": B, "seed": SEED_BOOT},
           "signflip": {"draws": B, "seed": SEED_FLIP}, "eligible": {"floor": nf, "raised": nr},
           "reproduction_max_abs_diff": repro_max, "family": fam, "joint": joint, "dominance": dom,
           "dominance_total_distribution": {int(k): int(v) for k, v in dist.items()},
           "frac_all_18": float(np.mean(total == 18)), "frac_at_least_17": float(np.mean(total >= 17))}
(P2 / "results.json").write_text(json.dumps(results, indent=1, default=float))

# reproducibility record
inputs = {str(run_dir(c, m, l) / "per_trajectory.csv"): sha(run_dir(c, m, l) / "per_trajectory.csv")
          for c in CONDS for m in PROB + BIN for l in LAMS}
inputs[str(run_dir("none", "B1", 0.0) / "per_trajectory.csv")] = sha(run_dir("none", "B1", 0.0) / "per_trajectory.csv")
for p in ["results/heldout_freeze/scenes.txt", "results/heldout_freeze/frozen.json", "data/metadata/test.jsonl",
          str(OUT / "configs.csv"), str(P2 / "SPEC.md"), "experiments/heldout/exploratory_phase2.py"]:
    inputs[p] = sha(p)
(P2 / "repro.json").write_text(json.dumps({"run_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "python": sys.version,
                                           "numpy": np.__version__, "pandas": pd.__version__, "platform": platform.platform(),
                                           "command": "python -m experiments.heldout.exploratory_phase2",
                                           "input_sha256": inputs}, indent=1))

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "legend.frameon": False, "axes.titlelocation": "left"})
pair_color = {PAIRS[0]: "#0072B2", PAIRS[1]: "#009E73", PAIRS[2]: "#999999", PAIRS[3]: "#D55E00"}

for ep, unit, scale, name in [("C", "collision-rate difference A - B (percentage points)", 100, "forest_collision"),
                              ("E", "extra-path difference A - B (cm)", 100, "forest_path")]:
    rows = fam_df[fam_df.ep == ep].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ys = np.arange(len(rows))[::-1]
    for y, (_, r) in zip(ys, rows.iterrows()):
        c = pair_color[(r.A, r.B)]
        ax.plot([scale * r.ci_lo, scale * r.ci_hi], [y, y], color=c, lw=1.5)
        ax.plot(scale * r["diff"], y, "o", color=c, ms=4)
        ax.text(1.01, y, f"Holm p {r.p_holm:.3f}", transform=ax.get_yaxis_transform(), va="center", fontsize=7)
    ax.set_yticks(ys, [f"{r.A} vs {r.B}, {r.condition}" for _, r in rows.iterrows()], fontsize=7)
    ax.axvline(0, color="0.6", lw=0.8)
    ax.set_xlabel(unit)
    ax.set_title("Exploratory (post hoc): paired scene-level differences at lambda = 1, marginal 95% intervals")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)

fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), sharex=True, sharey=True)
for i, (A, Bm) in enumerate(PAIRS[:2]):
    for j, cond in enumerate(CONDS):
        ax = axes[i, j]
        dc = 100 * (boot[(cond, A, 1, "C")] - boot[(cond, Bm, 1, "C")])
        de = 100 * (boot[(cond, A, 1, "E")] - boot[(cond, Bm, 1, "E")])
        ax.plot(dc[:3000], de[:3000], ".", ms=1.2, alpha=0.25, color=pair_color[(A, Bm)])
        jr = joint_df[(joint_df.A == A) & (joint_df.condition == cond)].iloc[0]
        ax.plot(100 * jr.dC, 100 * jr.dE, "k+", ms=8)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.axvline(0, color="0.5", lw=0.8)
        ax.set_title(f"{A} vs {Bm}\n{cond}: both lower in {jr.frac_both_negative:.0%}", fontsize=8)
for ax in axes[1]:
    ax.set_xlabel("collision difference (pp)")
for ax in axes[:, 0]:
    ax.set_ylabel("extra-path difference (cm)")
lo = axes[0, 0]
lo.text(0.03, 0.04, "fewer collisions,\nshorter paths", transform=lo.transAxes, fontsize=6, color="0.3")
lo.text(0.97, 0.04, "more collisions,\nshorter paths", transform=lo.transAxes, fontsize=6, color="0.3", ha="right")
lo.text(0.03, 0.96, "fewer collisions,\nlonger paths", transform=lo.transAxes, fontsize=6, color="0.3", va="top")
lo.text(0.97, 0.96, "more collisions,\nlonger paths", transform=lo.transAxes, fontsize=6, color="0.3", va="top", ha="right")
fig.suptitle("Exploratory: joint bootstrap distribution of paired differences at lambda = 1 "
             "(3,000 of 10,000 replicates; + = estimate; shares are bootstrap stability, not probabilities)", fontsize=7, x=0.0, ha="left")
fig.tight_layout()
fig.savefig(FIG / "joint_safety_efficiency.png")
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True)
for ax, cond in zip(axes, CONDS):
    for m in PROB + BIN:
        E = [est[(cond, m, l, "E")] for l in LAMS]
        C = [est[(cond, m, l, "C")] for l in LAMS]
        ax.plot(E, C, "-", color=COLORS[m], lw=1, label=m)
        for l in LAMS:
            eb, cb = boot[(cond, m, l, "E")], boot[(cond, m, l, "C")]
            ax.errorbar(est[(cond, m, l, "E")], est[(cond, m, l, "C")],
                        xerr=[[est[(cond, m, l, "E")] - np.percentile(eb, 2.5)], [np.percentile(eb, 97.5) - est[(cond, m, l, "E")]]],
                        yerr=[[est[(cond, m, l, "C")] - np.percentile(cb, 2.5)], [np.percentile(cb, 97.5) - est[(cond, m, l, "C")]]],
                        fmt="o", ms=3, color=COLORS[m], lw=0.7, capsize=0)
    ax.set_title(f"{cond} (test)")
    ax.set_xlabel("extra path (m)")
    ax.margins(0.05)
axes[0].set_ylabel("collision rate")
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1))
fig.suptitle("Exploratory: measured operating points (lambda 0.5, 1, 2) with marginal 95% bootstrap intervals", fontsize=8, x=0.0, ha="left")
fig.tight_layout()
fig.savefig(FIG / "pareto_uncertainty.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(4.6, 3.2))
grid = np.array([[dom_df[(dom_df.condition == c) & (dom_df.binary == bm) & (dom_df.lam == bl)].bootstrap_frequency.iloc[0]
                  for c in CONDS] for bm in BIN for bl in LAMS])
desc = np.array([[dom_df[(dom_df.condition == c) & (dom_df.binary == bm) & (dom_df.lam == bl)].descriptive_dominated.iloc[0]
                  for c in CONDS] for bm in BIN for bl in LAMS])
im = ax.imshow(grid, cmap="viridis", vmin=0, vmax=1, aspect="auto")
for i in range(grid.shape[0]):
    for j in range(grid.shape[1]):
        ax.text(j, i, f"{grid[i, j]:.2f}" + ("" if desc[i, j] else "\n(not dominated\nin the sample)"), ha="center", va="center",
                fontsize=6.5, color="white" if grid[i, j] < 0.6 else "black")
ax.set_xticks(range(3), CONDS)
ax.set_yticks(range(6), [f"{bm} lambda {bl:g}" for bm in BIN for bl in LAMS])
fig.colorbar(im, ax=ax, label="share of bootstrap replicates dominated")
ax.set_title("Exploratory: dominance stability of the 18 binary points", fontsize=8)
for s in ax.spines.values():
    s.set_visible(True)
fig.savefig(FIG / "dominance_heatmap.png")
plt.close(fig)
print("reproduction max abs diff", repro_max)
print("done")

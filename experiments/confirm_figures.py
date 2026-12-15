# Figures for the confirmatory experiment (descriptive; the decisions are in results/confirm_report/).
# Reads the read-only analysis outputs, writes only to results/confirm_figures/.
#   python -m experiments.confirm_figures
# Intervals: 95% whole-scene bootstrap (5,000 replicates, seed 2026), descriptive and not multiplicity-adjusted.
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("results/confirm_figures")
OUT.mkdir(exist_ok=True)
METHODS = ["B1", "B3A@0.5", "M2A@0.5", "B3D@0.05", "M2D@0.05"]
TICKS = {"B1": "B1\nno guidance", "B3A@0.5": "B3A\nbinary\n0.5", "M2A@0.5": "M2A\nprob.\n0.5",
         "B3D@0.05": "B3D\nbinary\n0.05", "M2D@0.05": "M2D\nprob.\n0.05"}
NAMES = {"B1": "B1 (no guidance)", "B3A@0.5": "B3A (binary, 0.5)", "M2A@0.5": "M2A (prob., 0.5)",
         "B3D@0.05": "B3D (binary, 0.05)", "M2D@0.05": "M2D (prob., 0.05)"}
COLORS = {"B1": "0.55", "B3A@0.5": "#000000", "M2A@0.5": "#0072B2", "B3D@0.05": "#D55E00", "M2D@0.05": "#009E73"}
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "legend.frameon": False, "axes.titlelocation": "left"})

d = pd.read_csv("results/confirm/analysis/per_trajectory.csv.gz")
sel = json.loads(Path("results/confirm_freeze/scene_selection.json").read_text())
d = d[d.position < sel["eligible_positions"][1]]                       # the 4,000 eligible mirror scenes
scene = d.groupby(["method", "position"]).agg(C=("collided", "mean"), L=("path_length_m", "mean")).reset_index()
C = {m: scene[scene.method == m].sort_values("position").C.to_numpy() for m in METHODS}
L = {m: scene[scene.method == m].sort_values("position").L.to_numpy() for m in METHODS}
ids = scene[scene.method == "B1"].sort_values("position").position.to_numpy()
pos_to_scene = d.drop_duplicates("position").set_index("position").scene
meta = {}
for line in open("data/metadata/confirm.jsonl"):
    r = json.loads(line)
    meta[r["scene_id"]] = r
floor = np.array([meta[pos_to_scene[p]]["mirror"]["bottom_z"] == 0 for p in ids])
n = len(ids)
R = np.random.default_rng(2026).integers(0, n, size=(5000, n))


def ci(x):
    b = x[R].mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


title = "Confirmatory experiment: 4,000 new scenes, noise 0.05, lambda = 1"
summary = {}

# 1. collision rate and extra path per method
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
for i, m in enumerate(METHODS):
    e, lo, hi = ci(C[m])
    axes[0].errorbar(i, 100 * e, yerr=[[100 * (e - lo)], [100 * (hi - e)]], fmt="o", color=COLORS[m], ms=5, capsize=3)
    axes[0].text(i, 100 * hi + 0.8, f"{100 * e:.1f}%", ha="center", fontsize=7)
    summary[m] = {"collision": e}
    if m != "B1":
        e2, lo2, hi2 = ci(L[m] - L["B1"])
        axes[1].errorbar(i, 100 * e2, yerr=[[100 * (e2 - lo2)], [100 * (hi2 - e2)]], fmt="o", color=COLORS[m], ms=5, capsize=3)
        axes[1].text(i, 100 * hi2 + 0.3, f"{100 * e2:.1f}", ha="center", fontsize=7)
        summary[m]["extra_path_cm"] = 100 * e2
for ax in axes:
    ax.set_xticks(range(len(METHODS)), [TICKS[m] for m in METHODS], fontsize=6.5)
    ax.margins(x=0.08)
axes[0].set_ylabel("collision rate (%)")
axes[0].set_ylim(0, 36)
axes[0].set_title("Guidance cuts collisions from 33% to 11-13%")
axes[1].set_ylabel("extra path vs B1 (cm)")
axes[1].set_title("All guided methods take about 20-24 cm longer paths")
axes[1].set_xlim(0.5, 4.5)
fig.suptitle(title + " (95% scene-bootstrap intervals)", fontsize=8, x=0.0, ha="left", y=1.04)
fig.savefig(OUT / "methods.png")
plt.close(fig)

# 2. paired contrasts
cons = [("A: M2A - B3A (confirmatory)", C["M2A@0.5"] - C["B3A@0.5"], "#0072B2"),
        ("H2: M2D - B3D (confirmatory)", C["M2D@0.05"] - C["B3D@0.05"], "#009E73"),
        ("H3: interaction (confirmatory)", (C["M2A@0.5"] - C["B3A@0.5"]) - (C["M2D@0.05"] - C["B3D@0.05"]), "0.3"),
        ("M2D - M2A (descriptive)", C["M2D@0.05"] - C["M2A@0.5"], "0.6"),
        ("B3D - B3A (descriptive)", C["B3D@0.05"] - C["B3A@0.5"], "#D55E00")]
paths = [("B: M2A - B3A (confirmatory)", L["M2A@0.5"] - L["B3A@0.5"], "#0072B2"),
         ("M2D - B3D (descriptive)", L["M2D@0.05"] - L["B3D@0.05"], "#009E73")]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.4, 1]})
for ax, rows, scale, unit in [(axes[0], cons, 100, "collision difference (pp)"), (axes[1], paths, 100, "path difference (cm)")]:
    for k, (lab, x, col) in enumerate(rows):
        e, lo, hi = ci(x)
        y = len(rows) - k
        ax.plot([scale * lo, scale * hi], [y, y], color=col, lw=2)
        ax.plot(scale * e, y, "o", color=col, ms=5)
        ax.text(scale * hi + 0.15, y, f"{scale * e:+.2f}", va="center", fontsize=7)
        summary[lab] = [scale * e, scale * lo, scale * hi]
    ax.set_yticks(range(len(rows), 0, -1), [r[0] for r in rows], fontsize=7)
    ax.axvline(0, color="0.6", lw=0.8)
    ax.set_xlabel(unit)
axes[0].set_title("Probability weighting: fewer collisions")
axes[1].set_title("and slightly shorter paths")
fig.suptitle(title + " (paired, 95% scene-bootstrap intervals; decisions used the pre-registered e-tests)",
             fontsize=7.5, x=0.0, ha="left", y=1.04)
fig.tight_layout()
fig.savefig(OUT / "contrasts.png")
plt.close(fig)

# 3. strata
fig, ax = plt.subplots(figsize=(4.6, 2.8))
for j, (mask, lab) in enumerate([(floor, f"floor-contact mirrors (n = {floor.sum()})"), (~floor, f"raised mirrors (n = {(~floor).sum()})")]):
    for i, m in enumerate(METHODS):
        x = C[m][mask]
        b = x[np.random.default_rng(7 + j).integers(0, len(x), size=(5000, len(x)))].mean(1)
        e = x.mean()
        ax.errorbar(i + (j - 0.5) * 0.3, 100 * e, yerr=[[100 * (e - np.percentile(b, 2.5))], [100 * (np.percentile(b, 97.5) - e)]],
                    fmt="o" if j == 0 else "s", color=COLORS[m], ms=4, capsize=2, mfc=COLORS[m] if j == 0 else "white")
ax.plot([], [], "o", color="0.3", label="floor-contact mirrors (filled)")
ax.plot([], [], "s", color="0.3", mfc="white", label="raised mirrors (open)")
ax.set_xticks(range(len(METHODS)), [TICKS[m] for m in METHODS], fontsize=6.5)
ax.set_ylabel("collision rate (%)")
ax.set_ylim(0, 36)
ax.legend(fontsize=7, loc="upper right")
ax.set_title("Raised mirrors stay hard for every method", fontsize=9)
fig.savefig(OUT / "strata.png")
plt.close(fig)

# 4. safety and efficiency together
fig, ax = plt.subplots(figsize=(3.8, 3.0))
for m in METHODS[1:]:
    ec, lc, hc = ci(C[m])
    el, ll, hl = ci(L[m] - L["B1"])
    ax.errorbar(100 * el, 100 * ec, xerr=[[100 * (el - ll)], [100 * (hl - el)]], yerr=[[100 * (ec - lc)], [100 * (hc - ec)]],
                fmt="o", color=COLORS[m], ms=5, capsize=2, label=NAMES[m])
ax.set_xlabel("extra path vs B1 (cm)")
ax.set_ylabel("collision rate (%)")
ax.set_title("Lower-left is better", fontsize=9)
ax.legend(fontsize=6.5, loc="upper left")
ax.margins(0.2)
fig.savefig(OUT / "safety_efficiency.png")
plt.close(fig)

(OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
print(json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in summary.items()}, default=float)[:900])

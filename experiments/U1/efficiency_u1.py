# Runtime of B3A, B3D, M2A and M2D from the U1 logs (nothing is timed or planned here).
#   python -m experiments.U1.efficiency_u1
# batch_seconds in the logs is the time of one call to sample(): 16 trajectories, 500 steps, guidance included.
# U1 ran 4 processes at a time, so absolute times are inflated; only paired ratios are used for comparisons.
# Writes results/U1/explain/{efficiency.json, runtime_scenes.csv} and results/U1/figures/runtime.png
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.U1.u1_config import LAMBDAS, OUT

CONDS = ["clean", "noise_0.05", "blur_2", "blur_4"]
METHODS = ["B3A@0.5", "M2A@0.5", "B3D@0.05", "M2D@0.05"]
PAIRS = [("M2A@0.5", "B3A@0.5"), ("M2D@0.05", "B3D@0.05"), ("B3D@0.05", "B3A@0.5")]


def run_dir(cond, m, lam):
    return OUT / "runs" / cond / m.replace("@", "_pi") / f"lam{lam:g}_steps500"


rows, overhead = [], []
for cond in CONDS:
    for m in METHODS:
        for lam in LAMBDAS:
            d = run_dir(cond, m, lam)
            s = pd.read_csv(d / "per_scene.csv").merge(pd.read_csv(d / "columns.csv")[["scene", "n_cells"]], on="scene")
            rows.append(s[["scene", "seconds", "n_cells"]].assign(condition=cond, method=m, lam=lam))
            total = json.loads((d / "summary.json").read_text())["seconds"]
            overhead.append({"condition": cond, "method": m, "lam": lam, "total": total,
                             "other_per_scene": (total - s.seconds.sum()) / len(s)})
t = pd.concat(rows)
t.to_csv(OUT / "explain" / "runtime_scenes.csv", index=False)
o = pd.DataFrame(overhead)
b1 = pd.read_csv(OUT / "runs/none/B1/lam0_steps500/per_scene.csv")
b1_total = json.loads((OUT / "runs/none/B1/lam0_steps500/summary.json").read_text())["seconds"]
b1_other = (b1_total - b1.seconds.sum()) / len(b1)
g = t[t.n_cells > 0]
res = {"b1_sampling_median": b1.seconds.median(), "b1_other_per_scene": b1_other}

# same scene, condition and lambda; scenes resampled for the interval
rng = np.random.default_rng(0)
res["ratios"] = []
w = g.pivot_table(index=["condition", "scene", "lam"], columns="method", values="seconds")
cells = g.pivot_table(index=["condition", "scene"], columns="method", values="n_cells")
for a, b in PAIRS:
    r = np.log(w[a] / w[b]).dropna().groupby(level="scene").mean()
    boot = [r.to_numpy()[rng.integers(0, len(r), len(r))].mean() for _ in range(2000)]
    c = cells[[a, b]].dropna()
    res["ratios"].append({"A": a, "B": b, "ratio": float(np.exp(r.mean())), "lo": float(np.exp(np.percentile(boot, 2.5))),
                          "hi": float(np.exp(np.percentile(boot, 97.5))), "scenes": len(r),
                          "same_cells": bool((c[a] == c[b]).all()), "cell_ratio": float(c[a].sum() / c[b].sum())})
by_cond = []
for cond in CONDS:
    for a, b in PAIRS[:2]:
        by_cond.append({"condition": cond, "A": a, "B": b, "ratio": float(np.exp(np.log(w.loc[cond][a] / w.loc[cond][b]).mean()))})
res["ratio_by_condition"] = by_cond
# the guidance strength does not change the work, so the 7 lambdas are repeats: their spread is timing noise
rep = g.groupby(["condition", "method", "scene"]).seconds.agg(["mean", "std", "min", "max"])
res["repeat_cv_median"] = float((rep["std"] / rep["mean"]).median())
res["repeat_max_over_min_p90"] = float((rep["max"] / rep["min"]).quantile(.9))
# time against number of cells
fit = {}
for m in METHODS:
    x = g[g.method == m]
    A = np.stack([np.ones(len(x)), x.n_cells], 1)
    beta, *_ = np.linalg.lstsq(A, x.seconds, rcond=None)
    fit[m] = {"intercept_s": float(beta[0]), "ms_per_cell": float(1000 * beta[1]), "r2": float(1 - ((x.seconds - A @ beta)**2).sum() / ((x.seconds - x.seconds.mean())**2).sum())}
res["fit"] = fit
tab = []
for cond in CONDS:
    for m in METHODS:
        x = g[(g.condition == cond) & (g.method == m)]
        y = o[(o.condition == cond) & (o.method == m)]
        tab.append({"condition": cond, "method": m, "scenes": x.scene.nunique(), "cells": x.n_cells.mean(), "sampling_median": x.seconds.median(),
                    "sampling_mean": x.seconds.mean(), "other_ms": 1000 * y.other_per_scene.mean(), "other_minus_b1_ms": 1000 * (y.other_per_scene.mean() - b1_other),
                    "end_to_end": (y.total / 200).mean()})
res["table"] = tab
(OUT / "explain" / "efficiency.json").write_text(json.dumps(res, indent=1))

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
col = {"B3A@0.5": "#000000", "M2A@0.5": "#0072B2", "B3D@0.05": "#D55E00", "M2D@0.05": "#009E73"}
x = g[(g.condition == "noise_0.05")].groupby(["method", "scene"]).agg(s=("seconds", "median"), n=("n_cells", "first"))
for ax, pair, name in [(axes[0], ("B3A@0.5", "M2A@0.5"), "support 0.5"), (axes[1], ("B3D@0.05", "M2D@0.05"), "support 0.05, decoupled")]:
    for m, mk in zip(pair, ["o", "x"]):
        ax.plot(x.loc[m].n, x.loc[m].s, mk, ms=4, mew=0.9, alpha=0.6, mfc="none", color=col[m], label=m)
    ax.set_title(f"noise_0.05, {name}", loc="left", fontsize=9)
    ax.set_xlabel("supported floor cells")
    ax.set_ylabel("sampling time per scene (s)")
    ax.set_xlim(0); ax.set_ylim(0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "figures" / "runtime.png", dpi=200, bbox_inches="tight")
if __name__ == "__main__":
    print(json.dumps({k: v for k, v in res.items() if k != "table"}, indent=1))
    print(pd.DataFrame(tab).round(3).to_string())

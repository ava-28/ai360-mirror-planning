# Summary of the benchmark.   python -m experiments.benchmark.analyze   -> results/benchmark/benchmark.json
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("results/benchmark")
d = pd.read_csv(OUT / "timings.csv")
det = pd.read_csv(OUT / "detector_linux.csv")
parts = ["projection", "weights", "gradient", "prior", "sampler_other", "sampling", "total"]
res = {"n": len(d), "methods": {}, "ratios": [], "detector_ms": {}, "memory": json.loads((OUT / "memory.json").read_text())}
for m, g in d.groupby("method"):
    res["methods"][m] = {"cells": float(g.n_cells.median()), **{p: float(g[p].median()) for p in parts}, "q25": float(g.total.quantile(.25)), "q75": float(g.total.quantile(.75)),
                         "repeat_cv": float(g.groupby("scene").total.agg(lambda x: x.std() / x.mean()).median()), "gradient_share": float((g.gradient / g.sampling).median())}
w = d.pivot_table(index=["scene", "repeat"], columns="method", values="total")
rng = np.random.default_rng(0)
for a, b in [("M2A@0.5", "B3A@0.5"), ("M2D@0.05", "B3D@0.05"), ("B3D@0.05", "B3A@0.5"), ("M2D@0.05", "B3A@0.5")]:
    r = np.log(w[a] / w[b]).groupby("scene").mean().to_numpy()
    boot = np.exp([r[rng.integers(0, len(r), len(r))].mean() for _ in range(5000)])
    res["ratios"].append({"A": a, "B": b, "ratio": float(np.exp(r.mean())), "lo90": float(np.percentile(boot, 5)), "hi90": float(np.percentile(boot, 95))})
for k, g in det.groupby("device"):
    res["detector_ms"][k] = {"median": 1000 * g.detector.median(), "q25": 1000 * g.detector.quantile(.25), "q75": 1000 * g.detector.quantile(.75), "load": 1000 * g.load.median()}
res["cpu_over_wall_min"] = float((d.cpu / d.total).min())
(OUT / "benchmark.json").write_text(json.dumps(res, indent=1))
if __name__ == "__main__":
    print(json.dumps(res["detector_ms"]), json.dumps(res["methods"], indent=0))

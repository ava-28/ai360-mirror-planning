# Phase 3 (review 5 request): sensitivity of existing per-scene path differences to the clipping bound.
# Descriptive only, on the saved exploratory held-out contrasts (283 eligible mirror scenes); no new simulation.
#   python -m experiments.heldout.phase3_clipping -> results/heldout/phase3_power_design/clipping_sensitivity.csv
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.heldout import phase3_lib as L

P3 = Path("results/heldout/phase3_power_design")
z = np.load(P3 / "per_scene_contrasts.npz")
rows = []
for key in sorted(k for k in z.files if k.endswith("__P")):
    d = z[key].astype(float)
    r = {"contrast": key, "n": len(d), "mean_unclipped_cm": 100 * d.mean(), "max_abs_cm": 100 * np.abs(d).max(),
         "p99_abs_cm": 100 * np.quantile(np.abs(d), 0.99)}
    for B in (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0):
        x = np.clip(d, -B, B)
        r[f"n_clipped_B{B}"] = int(np.sum(np.abs(d) > B))
        r[f"mean_clipped_B{B}_cm"] = 100 * x.mean()
    for B in (1.0, 2.0, 5.0, 8.0):
        x = np.clip(d, -B, B)
        r[f"e_upper_bound_B{B}_cm"] = 100 * L.bounded_mean_upper_bound(x, B, 0.025, L.BET_LAMS)
    rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(P3 / "clipping_sensitivity.csv", index=False)
cols = ["contrast", "n", "mean_unclipped_cm", "max_abs_cm", "n_clipped_B1.0", "n_clipped_B2.0", "n_clipped_B5.0",
        "mean_clipped_B1.0_cm", "mean_clipped_B5.0_cm", "e_upper_bound_B2.0_cm", "e_upper_bound_B5.0_cm",
        "e_upper_bound_B8.0_cm"]
print(df[df.contrast.str.match(r"H[123]__")][cols].round(2).to_string())
print("all contrasts: total clipped at 5 m:", int(df["n_clipped_B5.0"].sum()), "at 3 m:", int(df["n_clipped_B3.0"].sum()),
      "at 2 m:", int(df["n_clipped_B2.0"].sum()), "at 1 m:", int(df["n_clipped_B1.0"].sum()),
      "of", int(df.n.sum()), "scene-contrasts; max |d|", round(df.max_abs_cm.max(), 1), "cm")

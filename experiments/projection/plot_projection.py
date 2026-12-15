# Original vs corrected floor projection at several temperatures, on real validation logits.
#   python -m experiments.projection.plot_projection
# Writes results/projection/projection_vs_temperature.png|pdf

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from geometry.projection.camera import Camera
from geometry.projection.floor_projection import (CELL, GRID_MIN, N_CELLS, occupancy_map, sigmoid, support_level,
                                                  supported_map)
from trajectory_planner import trajectory as tr

run = Path("outputs/seed0")
T_fit = json.loads(Path("results/E1/e1_metrics.json").read_text())["seed0"]["temperature"]
pi_s = json.loads(Path("results/projection/support_selection_seed0.json").read_text())["chosen_pi_s"]
level = support_level(T_fit, pi_s)
ids = (run / "val_ids.txt").read_text().split()
logits = np.load(run / "val_logits.npy", mmap_mode="r")
meta = {}
with open("data/metadata/val.jsonl") as f:
    for line in f:
        r = json.loads(line)
        meta[r["scene_id"]] = r

mirror = next(s for s in ids if meta[s]["has_mirror"] and meta[s]["mirror"]["bottom_z"] == 0)
free = next(s for s in ids if not meta[s]["has_mirror"])
scales = [0.25, 1, 4]
extent = [GRID_MIN, GRID_MIN + N_CELLS * CELL] * 2

fig, axes = plt.subplots(2, 2 * len(scales), figsize=(4 * 2 * len(scales) / 1.4, 7.5))
for row, sid in zip(axes, [mirror, free]):
    l = np.asarray(logits[ids.index(sid)], dtype=np.float32)
    cam = Camera.from_metadata(meta[sid]["camera"])
    for j, k in enumerate(scales):
        T = k * T_fit
        old = occupancy_map(sigmoid(l / T), cam)
        new, support = supported_map(l, cam, T, level)
        for ax, p, name in [(row[j], old, "original rule"), (row[len(scales) + j], new, f"corrected (pi_s={pi_s})")]:
            ax.imshow(p, origin="lower", extent=extent, cmap="magma", vmin=0, vmax=1)
            cells = int((p > 1e-3).sum())
            ax.set_title(f"{sid}\n{name}, T = {k} x T_fit\ncells > 1e-3: {cells}, max p {p.max():.2f}", fontsize=8)
            if meta[sid]["mirror"]:
                (a0, a1), (b0, b1) = meta[sid]["mirror"]["floor_segment"]
                ax.plot([a0, b0], [a1, b1], color="cyan", lw=1.5)
            ax.plot(*tr.START, "go", ms=5)
            ax.plot(*tr.GOAL, "w*", ms=8)
            ax.set_xlim(-2.5, 2.5)
            ax.set_ylim(-2, 3.5)
            ax.set_aspect("equal")
fig.suptitle("Floor maps from the same validation logits. Cyan = true mirror footprint. "
             "Original rule: geometry and phantom cells change with T. Corrected: same support at every T.", fontsize=9)
fig.tight_layout()
out = Path("results/projection")
for ext in ["png", "pdf"]:
    fig.savefig(out / f"projection_vs_temperature.{ext}", dpi=120)
print("saved", out / "projection_vs_temperature.png", "scenes:", mirror, free)

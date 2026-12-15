# Example scenes from the confirmatory experiment: what the detector saw and the 16 planned paths per method.
# Reads the stored trajectories (results/confirm/planning/scenes) and the frozen logits; plans nothing new.
# Writes only to results/confirm_figures/.
#   python -m experiments.confirm_trajectories
#
# Scenes are picked by fixed rules (ties go to the lowest position), so the figure shows both directions:
#   1. guidance works: B1 collides most while B3A and M2A both have no collisions (floor-contact mirror)
#   2. M2A helps most: largest (B3A collisions - M2A collisions) (floor-contact mirror)
#   3. B3A helps most: largest (M2A collisions - B3A collisions) (floor-contact mirror)
#   4. raised mirror: among raised mirrors where B3A and M2A together hit at least 28 of 32 times, the one where
#      the M2A paths moved furthest from the unguided B1 paths (guidance acted, yet the paths still hit)
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from geometry.projection.camera import Camera
from geometry.projection.floor_projection import CELL, GRID_MIN, sigmoid, support_level, supported_map
from trajectory_planner import trajectory as tr

OUT = Path("results/confirm_figures")
OUT.mkdir(exist_ok=True)
SCENES = Path("results/confirm/planning/scenes")
LOGITS = Path("outputs/confirm_seed0/noise_0.05")
SHOW = [("B1", "0.6", "B1 no guidance"), ("B3A@0.5", "#000000", "B3A binary"), ("M2A@0.5", "#0072B2", "M2A prob.")]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False,
                     "axes.titlelocation": "left"})

design = json.loads(Path("results/confirm_freeze/design.json").read_text())
sel = json.loads(Path("results/confirm_freeze/scene_selection.json").read_text())
T = design["temperature"]
meta = {}
for line in open("data/metadata/confirm.jsonl"):
    r = json.loads(line)
    meta[r["scene_id"]] = r

# collisions out of 16, per scene and method
d = pd.read_csv("results/confirm/analysis/per_trajectory.csv.gz")
d = d[d.position < sel["eligible_positions"][1]]
k = d.pivot_table(index=["position", "scene"], columns="method", values="collided", aggfunc="sum").reset_index()
k["floor"] = [meta[s]["mirror"]["bottom_z"] == 0 for s in k.scene]
k = k.sort_values("position")

fl, ra = k[k.floor], k[~k.floor]
ok = fl[(fl["B3A@0.5"] == 0) & (fl["M2A@0.5"] == 0)]
picks = [
    ("guidance works", ok.loc[ok["B1"].idxmax()]),
    ("M2A helps most", fl.loc[(fl["B3A@0.5"] - fl["M2A@0.5"]).idxmax()]),
    ("B3A helps most", fl.loc[(fl["M2A@0.5"] - fl["B3A@0.5"]).idxmax()]),
]
bad = ra[ra["B3A@0.5"] + ra["M2A@0.5"] >= 28].copy()
moved = []
for pos, sid in zip(bad.position, bad.scene):
    z = np.load(SCENES / f"{int(pos):05d}_{sid}.npz")
    moved.append(np.abs(z["M2A@0.5/tau"] - z["B1/tau"]).max(axis=2).mean())
bad["moved"] = moved
picks.append(("raised mirror", bad.loc[bad["moved"].idxmax()]))

ids = (LOGITS / "confirm_ids.txt").read_text().split()
logits = np.load(LOGITS / "confirm_logits.npy", mmap_mode="r")
n_grid = int(round(-2 * GRID_MIN / CELL))
ext = [GRID_MIN, -GRID_MIN, GRID_MIN, -GRID_MIN]

fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.6), gridspec_kw={"height_ratios": [1, 1.25]})
for j, (what, row) in enumerate(picks):
    sid, pos = row.scene, int(row.position)
    r = meta[sid]
    raw = np.asarray(logits[ids.index(sid)], np.float32)

    # top: camera image with the detector's calibrated probability where it is above 0.05
    ax = axes[0, j]
    ax.imshow(Image.open(f"data/rgb/confirm/{sid}.png"))
    p_img = sigmoid(raw / T)
    ax.imshow(np.ma.masked_where(p_img < 0.05, p_img), cmap="Blues", vmin=0, vmax=1, alpha=0.6)
    ax.set_axis_off()
    h = "floor-contact" if r["mirror"]["bottom_z"] == 0 else f"raised {r['mirror']['bottom_z'] * 100:.0f} cm"
    ax.set_title(f"{what}\n{sid}\n{h} mirror")

    # bottom: top-down view, detector map on the floor, true mirror, 16 paths per method
    ax = axes[1, j]
    p, sup = supported_map(raw, Camera.from_metadata(r["camera"]), T, support_level(T, 0.5), hard=False)
    ax.imshow(np.ma.masked_where(~sup, p), origin="lower", extent=ext, cmap="Blues", vmin=0, vmax=1)
    a, b = np.array(r["mirror"]["floor_segment"])
    ax.plot([a[0], b[0]], [a[1], b[1]], color="#D55E00", lw=2.5, solid_capstyle="butt", zorder=5)
    z = np.load(SCENES / f"{pos:05d}_{sid}.npz")
    for m, col, name in SHOW:
        for t in z[f"{m}/tau"]:
            ax.plot(t[:, 0], t[:, 1], color=col, lw=0.6, alpha=0.55)
        ax.plot([], [], color=col, label=f"{name}: {int(z[f'{m}/collided'].sum())}/16 hit")
    ax.plot(*tr.START, "o", color="k", ms=4, zorder=6)
    ax.plot(*tr.GOAL, "*", color="k", ms=7, zorder=6)
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2, 3.2)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.3), handlelength=1.2, borderaxespad=0)
    if j:
        ax.set_yticklabels([])
axes[1, 0].set_ylabel("y (m)")
fig.text(0.01, -0.04, "Top: camera image (clean render) with the detector's calibrated mirror probability (blue, shown above 0.05). "
         "Bottom: floor map that guides\nB3A and M2A (blue), true mirror base (orange), start (dot), goal (star), and the 16 stored "
         "paths per method (where B3A and M2A coincide, black lies under blue). Noise 0.05, lambda = 1.", fontsize=6.5, color="0.3", va="top")
fig.tight_layout()
fig.savefig(OUT / "trajectories.png")
plt.close(fig)
for what, row in picks:
    print(f"{what}: {row.scene} (position {int(row.position)}), collisions B1 {int(row['B1'])}, "
          f"B3A {int(row['B3A@0.5'])}, M2A {int(row['M2A@0.5'])} of 16")

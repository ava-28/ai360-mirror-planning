# More example scenes from the confirmatory experiment, drawn from the stored trajectories (nothing is re-planned).
# Writes only to results/confirm_figures/.
#   python -m experiments.confirm_trajectory_gallery
#
# Two galleries of 8 scenes each, drawn at random (seed 2026) from the 4,000 eligible mirror scenes:
#   gallery_successes.png  scenes where the unguided planner hits in at least 8 of 16 paths and M2A in none
#   gallery_random.png     scenes drawn with no condition on the outcome, to show what is typical
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from geometry.projection.camera import Camera
from geometry.projection.floor_projection import GRID_MIN, sigmoid, support_level, supported_map
from trajectory_planner import trajectory as tr

OUT = Path("results/confirm_figures")
SCENES = Path("results/confirm/planning/scenes")
LOGITS = Path("outputs/confirm_seed0/noise_0.05")
SHOW = [("B1", "0.6", "B1"), ("B3A@0.5", "#000000", "B3A"), ("M2A@0.5", "#0072B2", "M2A")]
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "legend.fontsize": 6, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False,
                     "axes.titlelocation": "left"})

design = json.loads(Path("results/confirm_freeze/design.json").read_text())
sel = json.loads(Path("results/confirm_freeze/scene_selection.json").read_text())
T = design["temperature"]
meta = {}
for line in open("data/metadata/confirm.jsonl"):
    r = json.loads(line)
    meta[r["scene_id"]] = r
ids = (LOGITS / "confirm_ids.txt").read_text().split()
logits = np.load(LOGITS / "confirm_logits.npy", mmap_mode="r")
ext = [GRID_MIN, -GRID_MIN, GRID_MIN, -GRID_MIN]

d = pd.read_csv("results/confirm/analysis/per_trajectory.csv.gz")
d = d[d.position < sel["eligible_positions"][1]]
k = d.pivot_table(index=["position", "scene"], columns="method", values="collided", aggfunc="sum").reset_index()


def gallery(rows, title, path):
    fig, axes = plt.subplots(4, 4, figsize=(7.2, 7.6), gridspec_kw={"height_ratios": [1, 1.25, 1, 1.25]})
    for i, row in enumerate(rows.itertuples()):
        sid, pos = row.scene, int(row.position)
        r = meta[sid]
        raw = np.asarray(logits[ids.index(sid)], np.float32)
        top, bot = axes[2 * (i // 4), i % 4], axes[2 * (i // 4) + 1, i % 4]
        top.imshow(Image.open(f"data/rgb/confirm/{sid}.png"))
        p_img = sigmoid(raw / T)
        top.imshow(np.ma.masked_where(p_img < 0.05, p_img), cmap="Blues", vmin=0, vmax=1, alpha=0.6)
        top.set_axis_off()
        bz = r["mirror"]["bottom_z"]
        top.set_title(f"{sid}\n" + ("floor-contact" if bz == 0 else f"raised {bz * 100:.0f} cm"))
        p, sup = supported_map(raw, Camera.from_metadata(r["camera"]), T, support_level(T, 0.5), hard=False)
        bot.imshow(np.ma.masked_where(~sup, p), origin="lower", extent=ext, cmap="Blues", vmin=0, vmax=1)
        a, b = np.array(r["mirror"]["floor_segment"])
        bot.plot([a[0], b[0]], [a[1], b[1]], color="#D55E00", lw=2.2, solid_capstyle="butt", zorder=5)
        z = np.load(SCENES / f"{pos:05d}_{sid}.npz")
        for m, col, name in SHOW:
            for t in z[f"{m}/tau"]:
                bot.plot(t[:, 0], t[:, 1], color=col, lw=0.5, alpha=0.55)
        hits = [int(z[f"{m}/collided"].sum()) for m, _, _ in SHOW]
        bot.set_title("hits of 16: B1 %d, B3A %d, M2A %d" % tuple(hits), fontsize=6)
        bot.plot(*tr.START, "o", color="k", ms=3, zorder=6)
        bot.plot(*tr.GOAL, "*", color="k", ms=6, zorder=6)
        bot.set_xlim(-3, 3)
        bot.set_ylim(-2, 3.2)
        bot.set_aspect("equal")
        bot.set_xticks([-2, 0, 2])
        bot.set_yticks([-2, 0, 2])
        if i % 4:
            bot.set_yticklabels([])
    fig.suptitle(title, x=0.01, y=1.035, ha="left", fontsize=8)
    for m, col, name in SHOW:
        axes[0, 3].plot([], [], color=col, label=dict(B1="B1 no guidance", B3A="B3A binary", M2A="M2A prob.")[name])
    fig.legend(*axes[0, 3].get_legend_handles_labels(), loc="upper left", ncol=3, bbox_to_anchor=(0.005, 1.012))
    fig.text(0.01, 0.0, "Blue: detector probability (image) and the floor map that guides B3A and M2A. Orange: true mirror base. "
             "Dot: start, star: goal.\nLines: the 16 stored paths per method, with the paths that hit the mirror (out of 16) above "
             "each map. Noise 0.05, lambda = 1. Axes in metres.", fontsize=6, color="0.3", va="top")
    fig.tight_layout()
    fig.savefig(OUT / path)
    plt.close(fig)


rng = np.random.default_rng(2026)
win = k[(k["B1"] >= 8) & (k["M2A@0.5"] == 0)]
pick = win.iloc[np.sort(rng.choice(len(win), 8, replace=False))]
gallery(pick, f"Successes: unguided hits in at least 8 of 16 paths, M2A in none ({len(win)} of {len(k)} scenes; 8 drawn at random)",
        "gallery_successes.png")
pick = k.iloc[np.sort(rng.choice(len(k), 8, replace=False))]
gallery(pick, f"Random scenes, no condition on the outcome (8 of {len(k)} drawn at random)", "gallery_random.png")
print(f"success scenes: {len(win)} of {len(k)}; with B1 >= 8: {(k['B1'] >= 8).sum()}")
print(pick[["scene", "B1", "B3A@0.5", "M2A@0.5"]].to_string(index=False))

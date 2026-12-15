# Figure for the decoupled-support geometry check: where each column lands at the 0.5 level, at 0.05
# (coupled) and at 0.05 (decoupled), on three U1 scenes.
#   python -m experiments.U1.plot_geometry
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from experiments.U1.u1_config import LOGITS, OUT, t_fit, val_rows
from geometry.projection.camera import Camera
from geometry.projection.floor_projection import column_points, decoupled_columns, support_level, supported_columns
from perception.corruptions import corrupt

GEO = OUT / "geometry"
T = t_fit()
LO, HI = support_level(T, 0.05), support_level(T, 0.5)
offsets = json.loads((GEO / "decoupled_offsets.json").read_text())["conditions"]
rows_by_id = {r["scene_id"]: r for r in val_rows()}
ids_all = (LOGITS / "clean" / "val_ids.txt").read_text().split()

cols = pd.read_csv(GEO / "geometry_columns.csv")
low = cols[(cols.variant == "decoupled_0.05") & (cols.shared == 0) & (cols.rule == "line")]
picks = []
for cond, st in [("clean", "floor"), ("blur_2", "floor"), ("blur_2", "raised")]:
    d = low[(low.condition == cond) & (low.stratum == st)]
    picks.append((cond, st, d.scene.value_counts().index[0]))   # the scene with the most low-only columns

COLORS = {"0.5 level": "black", "0.05, coupled": "#E69F00", "0.05, decoupled": "#0072B2"}
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0), gridspec_kw={"height_ratios": [1, 1]})
for j, (cond, st, sid) in enumerate(picks):
    r = rows_by_id[sid]
    cam = Camera.from_metadata(r["camera"])
    img = np.asarray(Image.open(f"data/rgb/val/{sid}.png"), dtype=np.float32) / 255
    img = corrupt(img, cond, seed=ids_all.index(sid))
    ids = (LOGITS / cond / "val_ids.txt").read_text().split()
    l = np.asarray(np.load(LOGITS / cond / "val_logits.npy", mmap_mode="r")[ids.index(sid)], np.float32)
    ok_hi, r_hi, _ = supported_columns(l, HI)
    ok_lo, r_lo, _ = supported_columns(l, LO)
    ok_d, r_d, _, info = decoupled_columns(l, LO, HI, offsets[cond]["fallback_shift"])
    variants = {"0.05, coupled": (ok_lo, r_lo), "0.05, decoupled": (ok_d, r_d), "0.5 level": (ok_hi, r_hi)}

    ax = axes[0, j]
    ax.imshow(img)
    u = np.where(ok_lo)[0]
    pad = 25
    ax.set_xlim(max(u.min() - pad, 0), min(u.max() + pad, 255))
    v_all = np.concatenate([r_lo[u], r_d[u]])
    ax.set_ylim(min(v_all.max() + pad, 255), max(v_all.min() - 4 * pad, 0))
    for name, (ok, rows) in variants.items():
        uu = np.where(ok)[0]
        ax.plot(uu + 0.5, rows[uu] + 1.0, ".", ms=2.5, color=COLORS[name], label=name)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"{cond}, {'floor-contact' if st == 'floor' else 'raised'}\n"
                 f"{info['n_both']} shared, {info['n_low_only']} low-only", loc="left")

    ax = axes[1, j]
    a, b = np.array(r["mirror"]["floor_segment"])
    ax.plot([a[0], b[0]], [a[1], b[1]], color="0.6", lw=4, solid_capstyle="butt", label="true mirror (floor)")
    for name, (ok, rows) in variants.items():
        _, pts = column_points(ok, rows, cam)
        ax.plot(pts[:, 0], pts[:, 1], ".", ms=2.5, color=COLORS[name])
    ax.plot(*cam.pos[:2], "^", color="0.3", ms=5)
    ax.set_aspect("equal")
    ax.margins(0.08)
    ax.set_xlabel("x (m)")
    if j == 0:
        ax.set_ylabel("y (m)")
cam0 = axes[1, 0].lines[-1].get_xydata()[0]
axes[1, 0].annotate("camera", cam0, textcoords="offset points", xytext=(6, -2), fontsize=7, color="0.3")
handles = [plt.Line2D([], [], ls="", marker=".", ms=7, color=c, label=n) for n, c in COLORS.items()]
handles.append(plt.Line2D([], [], color="0.6", lw=4, label="true mirror, floor line"))
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.text(0.0, 1.0, "Shared columns stay on the 0.5 edge and low-only columns follow its line, even where that edge is wrong",
         fontsize=9, va="bottom")
fig.tight_layout(rect=(0, 0.04, 1, 0.98))
fig.savefig(GEO / "decoupled_geometry.png")
print(picks)

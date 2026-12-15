# Scene-by-scene pictures for the U1 explanation: image, detector logits, probabilities, floor maps with the finished
# trajectories (lambda = 1), and the sideways push split by detector confidence.
#   python -m experiments.U1.explain_scenes        -> results/U1/figures/{scenes_five, scenes_binary_better}.png
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from experiments.U1.u1_config import LOGITS, OUT, t_fit, val_rows
from geometry.projection.camera import Camera
from geometry.projection.floor_projection import decoupled_map, sigmoid, support_level
from perception.corruptions import corrupt
from trajectory_planner import guidance as seg

T = t_fit()
LO, HI = support_level(T, 0.05), support_level(T, 0.5)
shifts = json.loads((OUT / "geometry" / "decoupled_offsets.json").read_text())["conditions"]
meta = {r["scene_id"]: r for r in val_rows()}
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 130, "savefig.bbox": "tight"})


def draw(jobs, name):
    fig, axes = plt.subplots(len(jobs), 6, figsize=(14, 2.55 * len(jobs)), gridspec_kw={"width_ratios": [1, 1.15, 1.15, 1, 1, 0.95]})
    for i, (cond, sid) in enumerate(jobs):
        r = meta[sid]
        ids = (LOGITS / cond / "val_ids.txt").read_text().split()
        k = ids.index(sid)
        l = np.asarray(np.load(LOGITS / cond / "val_logits.npy", mmap_mode="r")[k], np.float32)
        mask = np.array(Image.open(f"data/masks/val/{sid}.png")) > 127
        img = np.asarray(Image.open(f"data/rgb/val/{sid}.png").convert("RGB"), dtype=np.float32) / 255
        push = pd.read_csv(OUT / "explain" / f"push_{cond}.csv").set_index("scene").loc[sid]
        safe = np.sign(push.hit_left - push.hit_right)
        ax = axes[i, 0]
        ax.imshow(corrupt(img, cond, seed=k))
        ax.set_ylabel(f"{sid}\n{'noise' if cond.startswith('noise') else 'blur'}, {push.stratum}", fontsize=9)
        ax = axes[i, 1]
        im = ax.imshow(l, cmap="RdBu_r", vmin=-8, vmax=8)
        fig.colorbar(im, ax=ax, fraction=0.046, ticks=[-8, 0, 8])
        ax = axes[i, 2]
        im = ax.imshow(sigmoid(l / T), cmap="viridis", vmin=0, vmax=1)
        fig.colorbar(im, ax=ax, fraction=0.046, ticks=[0, 0.5, 1])
        for ax in axes[i, 1:3]:
            ax.contour(mask, [0.5], colors="w", linewidths=0.8)
        for ax in axes[i, :3]:
            ax.set_xticks([]), ax.set_yticks([])
            ax.spines[:].set_visible(False)
        a, b = np.array(r["mirror"]["floor_segment"])
        cam = Camera.from_metadata(r["camera"])
        for ax, m, col, hard in [(axes[i, 3], "B3D@0.05", "#D55E00", True), (axes[i, 4], "M2D@0.05", "#009E73", False)]:
            p, s, _ = decoupled_map(l, cam, T, LO, HI, shifts[cond]["fallback_shift"], hard=hard)
            ax.imshow(np.ma.masked_where(~s, -np.log1p(-p)), origin="lower", extent=[-4, 4, -4, 4], cmap="Blues", vmin=-1.5, vmax=6.9)
            tau = np.load(OUT / "runs" / cond / m.replace("@", "_pi") / "lam1_steps500" / "trajectories.npz")[f"{sid}/{m}"].astype(float)
            for t in tau:
                ax.plot(t[:, 0], t[:, 1], color=col, lw=0.8, alpha=0.7)
            ax.plot([a[0], b[0]], [a[1], b[1]], color="k", lw=2.5, solid_capstyle="butt")
            ax.plot([0, 0], [-1.5, 2.5], "o", color="k", ms=3)
            ax.text(0.03, 0.03, f"{(seg.min_clearance(tau, a, b) < seg.ROBOT_RADIUS).mean():.0%} collide", transform=ax.transAxes, color=col, fontsize=9)
            ax.set_xlim(-2.6, 2.6), ax.set_ylim(-1.9, 3.6)
            ax.set_aspect("equal")
            ax.set_xticks([-2, 0, 2]), ax.set_yticks([-1, 1, 3])
        ax = axes[i, 5]
        for j, (tag, col) in enumerate([("B3D", "#D55E00"), ("M2D", "#009E73")]):
            hi = push[f"{tag}_p_ge_0.9"] * safe
            lo = (push[f"{tag}_p_lt_0.5"] + push[f"{tag}_p_0.5_0.9"]) * safe
            ax.barh([1 - 0.2 + 0.4 * (1 - j), -0.2 + 0.4 * (1 - j)], [hi, lo], height=0.36, color=col)
        ax.axvline(0, color="0.4", lw=0.8)
        ax.set_yticks([1, 0], ["p ≥ 0.9", "p < 0.9"])
        ax.margins(x=0.1)
        if np.abs([push[f"{g}_{q}"] for g in ("B3D", "M2D") for q in ("p_ge_0.9", "p_lt_0.5", "p_0.5_0.9")]).max() < 0.5:
            ax.set_xlim(-1, 1)
            ax.text(0.5, 0.5, "no push", transform=ax.transAxes, ha="center", va="center", color="0.4", backgroundcolor="w")
        ax.locator_params(axis="x", nbins=3)
    for ax, t in zip(axes[0], ["camera image", "detector logits", "mirror probability", "binary (B3D)", "probabilistic (M2D)", "sideways push"]):
        ax.set_title(t, loc="left")
    axes[-1, 5].set_xlabel("← riskier side | safer side →")
    for ax in axes[-1, 3:5]:
        ax.set_xlabel("x (m)")
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    fig.savefig(OUT / "figures" / f"{name}.png")
    plt.close(fig)


draw([("noise_0.05", s) for s in ["val_010166", "val_010429", "val_010392", "val_010070", "val_010164"]], "scenes_five")
draw([("noise_0.05", "val_010386"), ("noise_0.05", "val_010399"), ("noise_0.05", "val_010250"), ("blur_2", "val_010222"), ("blur_2", "val_010470")],
     "scenes_binary_better")
print("saved")

"""Pipeline diagram with real intermediate outputs from one confirmatory scene (the scene of the animation).

Thumbnails are computed with the project's own functions: the clean render and noisy detector input, the stored
detector logits before and after temperature scaling, the contact points, the projected floor maps, and states of the
actual sampler (traced as in diffusion_animation.py). Writes architecture.svg (editable vector, text kept as text)
and architecture.png. The diagram itself is this script: edit the CARDS table and rerun.

    python -m experiments.visualization.architecture_diagram --data-root /path/to/private/AI360 --out docs/figures
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from experiments.confirm import core
from experiments.visualization.common import (COLOR, GREY_TEXT, MAP_CMAP, PROB_CMAP, STAGE, STAGE_EDGE, Data, args,
                                              draw_floor_map, draw_start_goal, draw_true_mirror, style)
from experiments.visualization.diffusion_animation import select_scene, traced_sample
from geometry.projection.camera import Camera
from geometry.projection.floor_projection import sigmoid, support_level, supported_columns, supported_map

W, H = 7.95, 4.95           # figure size (inches); layout below is in inches
CW, CH = 1.17, 1.62         # card width and height
GAP = 0.155
X0 = 0.12
ROW1, ROW2 = 3.02, 0.62     # card bottoms
STAGE_NAME = {"perception": "PERCEPTION", "calibration": "CALIBRATION", "geometry": "GEOMETRY",
              "guidance": "GUIDANCE", "planning": "DIFFUSION PLANNING", "evaluation": "EVALUATION"}


def card(ax, x, y, stage, num, title, sub, w=CW, h=CH):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.07", fc=STAGE[stage],
                                ec=STAGE_EDGE[stage], lw=0.9))
    ax.text(x + 0.07, y + h - 0.08, f"{num}", fontsize=8, fontweight="bold", color=STAGE_EDGE[stage], va="top")
    ax.text(x + (0.31 if num >= 10 else 0.24), y + h - 0.08, title, fontsize=7.7, va="top", ha="left", color="black", linespacing=1.05)
    ax.text(x + w / 2, y + 0.07, sub, fontsize=6.7, va="bottom", ha="center", color=GREY_TEXT, linespacing=1.1)


def thumb(fig, x, y, w, h):
    a = fig.add_axes([x / W, y / H, w / W, h / H])
    a.set_xticks([]), a.set_yticks([])
    for s in a.spines.values():
        s.set_linewidth(0.4)
        s.set_color("0.6")
    return a


def arrow(ax, p, q, color="0.25", ls="-", lw=1.0, rad=0.0, style_="-|>", ms=7):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style_, mutation_scale=ms, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def make(data, pos):
    sid = data.scenes[pos]
    meta, raw = data.meta[sid], data.logits(sid)
    cam = Camera.from_metadata(meta["camera"])
    T = data.T
    level = support_level(T, 0.5)
    clean, noisy = data.rgb(sid), data.noisy(sid)
    ok, rows, _ = supported_columns(raw, level)
    cols = np.where(ok)[0]
    p_map, sup = supported_map(raw, cam, T, level, hard=False)
    grad, _ = core.guidance_for("M2A@0.5", raw, cam, T, data.shift)
    states, times = traced_sample(core.prior(), grad, 1.0, n=16, n_steps=data.design["steps"], seed=pos)
    rec = data.record(pos)

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W), ax.set_ylim(0, H), ax.axis("off")

    xs = [X0 + i * (CW + GAP) for i in range(6)]
    TH = 0.98                                   # thumbnail height
    ty1, ty2 = ROW1 + 0.30, ROW2 + 0.30

    # stage bands (labels above each group of cards)
    def band(x_from, x_to, y, stage):
        ax.plot([x_from, x_to], [y, y], color=STAGE_EDGE[stage], lw=1.6, solid_capstyle="butt")
        ax.text((x_from + x_to) / 2, y + 0.04, STAGE_NAME[stage], ha="center", va="bottom", fontsize=7.2,
                color=STAGE_EDGE[stage], fontweight="bold")
    yb1, yb2 = ROW1 + CH + 0.07, ROW2 + CH + 0.07
    band(xs[0], xs[2] + CW, yb1, "perception")
    band(xs[3], xs[3] + CW, yb1, "calibration")
    band(xs[4], xs[5] + CW, yb1, "geometry")
    band(xs[0], xs[1] + CW, yb2, "guidance")
    band(xs[2], xs[3] + CW, yb2, "planning")
    band(xs[4], xs[5] + CW, yb2, "evaluation")

    # ---- row 1
    card(ax, xs[0], ROW1, "perception", 1, "Procedural\nMuJoCo scene", "seeded room,\none mirror")
    a = thumb(fig, xs[0] + 0.09, ty1, CW - 0.18, TH * 0.82)
    a.imshow(clean)
    card(ax, xs[1], ROW1, "perception", 2, "RGB camera +\nimage noise", "256 × 256 px,\nnoise std 0.05")
    a = thumb(fig, xs[1] + 0.09, ty1, CW - 0.18, TH * 0.82)
    a.imshow(noisy)
    card(ax, xs[2], ROW1, "perception", 3, "Mirror detector", "SegFormer-B0,\nfine-tuned")
    a = thumb(fig, xs[2] + 0.09, ty1, CW - 0.18, TH * 0.82)
    a.imshow(sigmoid(raw), cmap=PROB_CMAP, vmin=0, vmax=1)
    card(ax, xs[3], ROW1, "calibration", 4, "Temperature\nscaling", "p = σ(l / T),\nT fit on validation")
    a = thumb(fig, xs[3] + 0.09, ty1, CW - 0.18, TH * 0.82)
    a.imshow(sigmoid(raw / T), cmap=PROB_CMAP, vmin=0, vmax=1)
    a.contour(raw, levels=[0.0], colors="white", linewidths=0.4)
    card(ax, xs[4], ROW1, "geometry", 5, "Support and\ncontact rows", "lowest pixel above\np = 0.5, per column")
    a = thumb(fig, xs[4] + 0.09, ty1, CW - 0.18, TH * 0.82)
    yy, xx = np.where(sigmoid(raw / T) >= 0.05)
    r0, r1, c0, c1 = max(yy.min() - 18, 0), min(yy.max() + 18, 256), max(xx.min() - 18, 0), min(xx.max() + 18, 256)
    a.imshow(noisy.mean(-1), cmap="gray", vmin=0, vmax=1, alpha=0.6)
    a.contour(raw, levels=[level], colors="#3A3A3A", linewidths=0.4)
    a.plot(cols + 0.5, rows[cols] + 1.0, ".", color="#E69F00", ms=2.2, mew=0)
    a.set_xlim(c0, c1), a.set_ylim(r1, r0)
    card(ax, xs[5], ROW1, "geometry", 6, "Back-projection\n+ dilation", "camera model → 2 cm\nfloor grid, + 15 cm")
    a = thumb(fig, xs[5] + 0.09, ty1, CW - 0.18, TH * 0.82)
    draw_floor_map(a, p_map, sup, binary=False, alpha=1.0)
    draw_start_goal(a, ms=2.4)
    a.set_xlim(-2.6, 2.6), a.set_ylim(-2.0, 3.3), a.set_aspect("equal")

    for i in range(5):
        arrow(ax, (xs[i] + CW, ROW1 + CH / 2), (xs[i + 1], ROW1 + CH / 2))

    # ---- row 2
    card(ax, xs[0], ROW2, "guidance", 7, "Floor-map\nvalues", "binary (B3) or\ncalibrated (M2)")
    for k, (binary, lab) in enumerate([(True, "B3"), (False, "M2")]):
        a = thumb(fig, xs[0] + 0.07 + k * 0.53, ty2 + 0.12, 0.50, 0.66)
        draw_floor_map(a, p_map, sup, binary=binary, alpha=1.0)
        a.set_xlim(-1.4, 0.9), a.set_ylim(1.4, 3.4), a.set_aspect("auto")
        a.text(0.05, 0.05, lab, transform=a.transAxes, fontsize=6.8, fontweight="bold",
               color=COLOR["B3A@0.5" if binary else "M2A@0.5"])
    card(ax, xs[1], ROW2, "guidance", 8, "Log-survival\nguidance", "gradient at the\nTweedie estimate τ̂₀")
    ax.text(xs[1] + CW / 2, ROW2 + 0.82, "g(τ) =\nΣ w_c log(1 − p_c)", ha="center", va="center", fontsize=7.6,
            color="black", linespacing=1.3)

    card(ax, xs[2], ROW2, "planning", 9, "Guided reverse\ndiffusion", "exact mixture score,\n500 steps")
    picks = [0, int(np.searchsorted(-times, -0.08)), len(times) - 1]
    for k, s in enumerate(picks):
        a = thumb(fig, xs[2] + 0.07 + k * 0.355, ty2 + 0.24, 0.33, 0.60)
        for t in states[s]:
            a.plot(t[:, 0], t[:, 1], color=COLOR["M2A@0.5"], lw=0.35, alpha=0.55 if k < 2 else 0.8)
        a.set_xlim(-2.6, 2.6), a.set_ylim(-2.0, 3.3)
        a.text(0.5, -0.04, ["t = 1", f"t = {times[s]:.2f}", "t ≈ 0"][k], transform=a.transAxes, fontsize=6.4,
               ha="center", va="top", color=GREY_TEXT)
    card(ax, xs[3], ROW2, "planning", 10, "Sampled\ntrajectories", "16 paths per scene\nand method")
    a = thumb(fig, xs[3] + 0.09, ty2, CW - 0.18, TH * 0.82)
    for m in ["B3A@0.5", "M2A@0.5"]:
        for t in rec[f"{m}/tau"]:
            a.plot(t[:, 0], t[:, 1], color=COLOR[m], lw=0.45, alpha=0.75)
    draw_start_goal(a, ms=2.4)
    a.set_xlim(-2.6, 2.6), a.set_ylim(-2.0, 3.3), a.set_aspect("equal")

    card(ax, xs[4], ROW2, "evaluation", 11, "Collision\nevaluation", "exact clearance to\ntrue mirror < 15 cm")
    a = thumb(fig, xs[4] + 0.09, ty2, CW - 0.18, TH * 0.82)
    for m in ["B1", "B3A@0.5", "M2A@0.5"]:
        for t in rec[f"{m}/tau"]:
            a.plot(t[:, 0], t[:, 1], color=COLOR[m], lw=0.4, alpha=0.7)
    draw_true_mirror(a, meta, lw=1.6)
    a.set_xlim(-2.6, 2.6), a.set_ylim(-2.0, 3.3), a.set_aspect("equal")
    # ground truth box (simulator only)
    gx, gy, gw, gh = xs[5], ROW2, CW, CH
    ax.add_patch(FancyBboxPatch((gx, gy), gw, gh, boxstyle="round,pad=0,rounding_size=0.07", fc="white",
                                ec="black", lw=0.9, ls=(0, (3, 2))))
    ax.text(gx + gw / 2, gy + gh - 0.08, "Ground truth\n(simulator only)", fontsize=7.7, ha="center", va="top")
    ax.text(gx + gw / 2, gy + 0.07, "true mirror base;\nnot seen by planner", fontsize=6.7, ha="center",
            va="bottom", color=GREY_TEXT, linespacing=1.1)
    a = thumb(fig, gx + 0.09, ty2, gw - 0.18, TH * 0.82)
    draw_true_mirror(a, meta, lw=1.6)
    draw_start_goal(a, ms=2.4)
    a.set_xlim(-2.6, 2.6), a.set_ylim(-2.0, 3.3), a.set_aspect("equal")
    arrow(ax, (gx, ROW2 + CH / 2), (xs[4] + CW, ROW2 + CH / 2), color="black", ls=(0, (3, 2)))

    for i in range(3):
        arrow(ax, (xs[i] + CW, ROW2 + CH / 2), (xs[i + 1], ROW2 + CH / 2))
    arrow(ax, (xs[3] + CW, ROW2 + CH / 2), (xs[4], ROW2 + CH / 2))

    # row 1 -> row 2: routed through the gap between the rows
    ymid = ROW1 - 0.17
    xr, xl = xs[5] + CW / 2, xs[0] + CW / 2
    ax.plot([xr, xr], [ROW1, ymid], color="0.25", lw=1.0)
    ax.plot([xr, xl], [ymid, ymid], color="0.25", lw=1.0)
    arrow(ax, (xl, ymid), (xl, ROW2 + CH + 0.22))
    ax.text((xr + xl) / 2, ymid - 0.03, "floor map p_c on 2 cm cells", fontsize=6.9, ha="center", va="top",
            color=GREY_TEXT, bbox=dict(fc="white", ec="none", pad=1.0))

    # what the planner can use
    ax.text(X0, 0.07, "Planner inputs: only the noisy image (2) and what is computed from it (3-8). The clean render "
            "and the true mirror\ngeometry (dashed) are used only to generate the scene and to score collisions. "
            f"All thumbnails: scene {sid}.", fontsize=7, color=GREY_TEXT, ha="left", va="bottom", linespacing=1.3)
    return fig


def main():
    a = args(__doc__.splitlines()[0])
    style(7)
    plt.rcParams["savefig.bbox"] = "standard"     # keep the exact canvas; the layout is in inches
    data = Data(a.data_root)
    fig = make(data, select_scene(data))
    fig.savefig(a.out / "architecture.svg", bbox_inches=None)
    fig.savefig(a.out / "architecture.png", dpi=250, bbox_inches=None)
    plt.close(fig)


if __name__ == "__main__":
    main()

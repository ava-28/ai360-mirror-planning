"""Perception-to-planning breakdown for one real confirmatory scene (the scene of the diffusion animation).

Panels: clean render, the detector's noisy input, ground-truth mask, detector probabilities before and after
temperature scaling, supported columns and contact points, the projected floor maps (probability and binary) and
the stored planned paths. Every quantity is computed with the project's own functions from the stored logits and
records; nothing is re-planned. The detector is not re-run: its stored logits for this scene are used.

    python -m experiments.visualization.perception_breakdown --data-root /path/to/private/AI360 --out docs/figures
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from experiments.visualization.common import (COLOR, GREY_TEXT, LONG, MAP_CMAP, PROB_CMAP, Data, args,
                                              draw_floor_map, draw_paths, draw_start_goal, draw_true_mirror,
                                              floor_axes, save, style)
from experiments.visualization.diffusion_animation import select_scene
from geometry.projection.camera import Camera
from geometry.projection.floor_projection import sigmoid, support_level, supported_columns, supported_map

GT_TAG = "ground truth"
PRED_TAG = "predicted"


def tag(ax, text, gt=False):
    ax.text(0.98, 0.97, text, transform=ax.transAxes, ha="right", va="top", fontsize=6.5,
            color="white" if gt else "black",
            bbox=dict(boxstyle="round,pad=0.2", fc="black" if gt else "white", ec="black", lw=0.5))


def make(data, pos):
    sid = data.scenes[pos]
    meta, raw = data.meta[sid], data.logits(sid)
    cam = Camera.from_metadata(meta["camera"])
    T = data.T
    level = support_level(T, 0.5)                      # = 0: the 0.5 threshold is the same before and after scaling
    clean, noisy, mask = data.rgb(sid), data.noisy(sid), data.mask(sid)
    p_raw, p_cal = sigmoid(raw), sigmoid(raw / T)
    ok, rows, top = supported_columns(raw, level)
    cols = np.where(ok)[0]
    p_map, sup = supported_map(raw, cam, T, level, hard=False)
    rec = data.record(pos)

    # crop around the predicted mirror for panel 6, so the contact points are visible
    yy, xx = np.where(p_cal >= 0.05)
    pad = 22
    r0, r1 = max(yy.min() - pad, 0), min(yy.max() + pad, 256)
    c0, c1 = max(xx.min() - pad, 0), min(xx.max() + pad, 256)
    side = max(r1 - r0, c1 - c0)
    rc, cc = (r0 + r1) / 2, (c0 + c1) / 2
    r0, r1 = int(max(rc - side / 2, 0)), int(min(rc + side / 2, 256))
    c0, c1 = int(max(cc - side / 2, 0)), int(min(cc + side / 2, 256))

    # manual layout (inches) so rows, colour bars and legends never overlap
    W, left, gap = 7.2, 0.42, 0.20
    pw = (W - left - 0.05 - 2 * gap) / 3                 # panel width
    fh = pw * 5.3 / 5.2                                  # floor panels (equal aspect)
    title_h, cb_h, cb_lab = 0.26, 0.10, 0.42
    rows_h = [title_h + pw, title_h + pw + 0.12 + cb_h + cb_lab, title_h + fh + 0.38 + cb_h + cb_lab]
    cap_h = 0.52
    H = sum(rows_h) + cap_h + 0.05
    fig = plt.figure(figsize=(W, H))

    def box(x, y, w, h):
        return fig.add_axes([x / W, y / H, w / W, h / H])
    xs = [left + i * (pw + gap) for i in range(3)]
    y1 = H - 0.05 - title_h - pw
    y2 = y1 - title_h - pw
    y2cb = y2 - 0.12 - cb_h
    y3 = y2cb - cb_lab - title_h - fh
    y3cb = y3 - 0.38 - cb_h
    A = [box(x, y1, pw, pw) for x in xs] + [box(x, y2, pw, pw) for x in xs] + [box(x, y3, pw, fh) for x in xs]
    cax = box(xs[0], y2cb, 2 * pw + gap, cb_h)
    cax2 = box(xs[0], y3cb, 2 * pw + gap, cb_h)
    leg_ax = box(xs[2], y3cb - 0.35, pw, 0.45)
    for ax in A[:6]:
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

    A[0].imshow(clean)
    A[0].set_title("1  Clean render")
    tag(A[0], "not seen by detector")
    A[1].imshow(noisy)
    A[1].add_patch(plt.Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, ec="white", lw=0.8, ls="--"))
    A[1].set_title("2  Detector input (noise 0.05)")
    A[2].imshow(mask, cmap="gray", vmin=0, vmax=1)
    A[2].set_title("3  Mirror mask")
    tag(A[2], GT_TAG, gt=True)

    im = A[3].imshow(p_raw, cmap=PROB_CMAP, vmin=0, vmax=1)
    A[3].contour(raw, levels=[0.0], colors="white", linewidths=0.7)
    A[3].set_title("4  Before scaling, σ(l)")
    tag(A[3], PRED_TAG)
    A[4].imshow(p_cal, cmap=PROB_CMAP, vmin=0, vmax=1)
    A[4].contour(raw, levels=[0.0], colors="white", linewidths=0.7)
    A[4].set_title(f"5  Calibrated, σ(l / T), T = {T:.3f}")
    tag(A[4], PRED_TAG)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("mirror probability per pixel (white line: p = 0.5, the same pixels in 4 and 5)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)

    A[5].imshow(noisy[r0:r1, c0:c1].mean(-1), cmap="gray", vmin=0, vmax=1, alpha=0.6,
                extent=[c0, c1, r1, r0])
    A[5].contour(np.arange(c0, c1) + 0.5, np.arange(r0, r1) + 0.5, raw[r0:r1, c0:c1], levels=[level],
                 colors="#3A3A3A", linewidths=0.7)
    inside = (cols >= c0) & (cols < c1)
    A[5].plot(cols[inside] + 0.5, rows[cols[inside]] + 1.0, "o", color="#E69F00", mec="black", mew=0.3, ms=2.6)
    A[5].set_xlim(c0, c1), A[5].set_ylim(r1, r0)
    A[5].set_title("6  Contact point per column (zoom)")
    tag(A[5], PRED_TAG)
    A[5].legend(handles=[Line2D([], [], color="#3A3A3A", lw=0.8, label="p = 0.5 boundary"),
                         Line2D([], [], color="#E69F00", marker="o", mec="black", mew=0.3, lw=0, ms=3.5,
                                label=f"lowest pixel above it ({len(cols)} columns)")],
                loc="lower left", fontsize=6.2, handletextpad=0.3, borderaxespad=0.2, handlelength=1.2)

    for j, (ax, binary, title) in enumerate([(A[6], False, "7  Floor map, probability (M2A)"),
                                             (A[7], True, "8  Floor map, binary (B3A)"),
                                             (A[8], None, "9  Stored planned paths")]):
        floor_axes(ax)
        if binary is not None:
            mi = draw_floor_map(ax, p_map, sup, binary=binary)
            tag(ax, PRED_TAG)
        else:
            draw_floor_map(ax, p_map, sup, binary=False, alpha=0.35)
            for m in ["B1", "B3A@0.5", "M2A@0.5"]:
                draw_paths(ax, rec[f"{m}/tau"], m, lw=0.7 if m != "B3A@0.5" else 1.2, alpha=0.75,
                           zorder={"B1": 2, "B3A@0.5": 3, "M2A@0.5": 4}[m])
        draw_true_mirror(ax, meta, lw=2.2)
        draw_start_goal(ax, ms=3.8)
        ax.set_title(title)
        ax.set_xlabel("x (m)")
        if j == 0:
            ax.set_ylabel("y (m)")
        else:
            ax.set_yticklabels([])
    cb2 = fig.colorbar(mi, cax=cax2, orientation="horizontal")
    cb2.set_label("floor-cell value p_c (binary map: 1 − 10⁻³ on every supported cell)", fontsize=7)
    cb2.ax.tick_params(labelsize=6.5)
    hits = {m: int(rec[f"{m}/collided"].sum()) for m in ["B1", "B3A@0.5", "M2A@0.5"]}
    leg_ax.axis("off")
    leg_ax.legend(handles=[Line2D([], [], color=COLOR[m], lw=1.6, label=f"{LONG[m]}: {hits[m]}/16 hit")
                           for m in ["B1", "B3A@0.5", "M2A@0.5"]] +
                  [Line2D([], [], color="black", lw=2.2, label="true mirror base (ground truth)")],
                  loc="upper left", fontsize=6.5, borderaxespad=0, handlelength=1.5)
    fig.text(left / W, 0.006,
             f"Real confirmatory scene {sid}, the scene of the animation (selection rule in the README). Black tags mark "
             "ground truth, which the planner never\nsees; the true mirror base (black line) is used only to score "
             "collisions. Temperature scaling (T < 1) sharpens probabilities but leaves the\n0.5 boundary unchanged, so "
             "the supported columns and their floor positions do not depend on T; only the values in panel 7 do.",
             fontsize=6.4, color=GREY_TEXT, va="bottom", ha="left")
    info = {"scene": sid, "position": pos, "temperature": T, "n_supported_columns": int(len(cols)),
            "cells_below_0.99": int((sup & (p_map < 0.99)).sum()), "crop_rows_cols": [r0, r1, c0, c1],
            "n_supported_cells": int(sup.sum()), "max_floor_p": float(p_map.max()),
            "hits": hits, "mask_pixels": int(mask.sum()),
            "pixels_p_cal_ge_0.5": int((p_cal >= 0.5).sum()), "pixels_p_raw_ge_0.5": int((p_raw >= 0.5).sum())}
    return fig, info


def main():
    a = args(__doc__.splitlines()[0])
    style(7.5)
    data = Data(a.data_root)
    fig, info = make(data, select_scene(data))
    save(fig, a.out, "perception_to_planning")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()

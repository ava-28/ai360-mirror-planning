# Geometry check for the decoupled support, run before the full U1.
#   python -m experiments.U1.check_geometry
# 1. fallback shift per condition, from validation images used neither in the pilot nor in U1
# 2. on the U1 scenes: where columns land at the 0.5 level, at 0.05 (coupled) and at 0.05 (decoupled)
# 3. figure with a few scenes
# Writes results/U1/geometry/{decoupled_offsets.json, geometry_check.md, geometry_columns.csv, *.png}
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.U1.u1_config import CONDITIONS, LOGITS, OUT, make_scene_list, stratum, t_fit, val_rows
from geometry.projection.camera import Camera
from geometry.projection.floor_projection import (column_points, decoupled_columns, decoupled_map,
                                                  support_level, supported_columns, supported_map,
                                                  true_footprint)

GEO = OUT / "geometry"
GEO.mkdir(parents=True, exist_ok=True)
T = t_fit()
LO, HI = support_level(T, 0.05), support_level(T, 0.5)
rows_by_id = {r["scene_id"]: r for r in val_rows()}
u1 = make_scene_list()
pilot = Path("results/U1_pilot/scenes.txt").read_text().split()
unused = [s for s in rows_by_id if s not in set(u1) | set(pilot)]


def load(cond):
    ids = (LOGITS / cond / "val_ids.txt").read_text().split()
    return np.load(LOGITS / cond / "val_logits.npy", mmap_mode="r"), {s: i for i, s in enumerate(ids)}


def image_offsets(logits):
    ok_lo, r_lo, _ = supported_columns(logits, LO)
    ok_hi, r_hi, _ = supported_columns(logits, HI)
    return (r_lo - r_hi)[ok_hi]


def range_error(pts, cam_xy, seg):
    # distance from the camera's floor position to the column's floor point, minus the distance to the
    # nearest point of the true mirror segment (positive = the column lands beyond the mirror)
    a, b = np.array(seg)
    t = np.clip((pts - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    near = a + t[:, None] * (b - a)
    return np.linalg.norm(pts - cam_xy, axis=1) - np.linalg.norm(near - cam_xy, axis=1)


# 1. fallback shifts
offsets = {}
for cond in CONDITIONS:
    logits, index = load(cond)
    per_image = [np.median(o) for o in (image_offsets(np.asarray(logits[index[s]], np.float32)) for s in unused) if len(o)]
    offsets[cond] = {"fallback_shift": float(np.median(per_image)) if per_image else 0.0,
                     "n_images": len(per_image), "q25": float(np.percentile(per_image, 25)) if per_image else None,
                     "q75": float(np.percentile(per_image, 75)) if per_image else None}
    print(cond, offsets[cond], flush=True)
(GEO / "decoupled_offsets.json").write_text(json.dumps({"T_fit": T, "level_lo": LO, "level_hi": HI,
                                                        "images": "validation, not in pilot or U1", "conditions": offsets}, indent=1))

# 2. per-column geometry on the U1 scenes
out_rows = []
spread = []
for cond in CONDITIONS:
    logits, index = load(cond)
    for sid in u1:
        r = rows_by_id[sid]
        l = np.asarray(logits[index[sid]], np.float32)
        cam = Camera.from_metadata(r["camera"])
        ok_hi, r_hi, top = supported_columns(l, HI)
        ok_lo, r_lo, _ = supported_columns(l, LO)
        ok_d, r_d, _, info = decoupled_columns(l, LO, HI, offsets[cond]["fallback_shift"])
        o = (r_lo - r_hi)[ok_hi]
        if len(o) >= 5:
            spread.append((cond, stratum(r), np.percentile(o, 75) - np.percentile(o, 25)))
        for variant, ok, rows in [("half", ok_hi, r_hi), ("coupled_0.05", ok_lo, r_lo), ("decoupled_0.05", ok_d, r_d)]:
            cols, pts = column_points(ok, rows, cam)
            err = range_error(pts, np.array(cam.pos[:2]), r["mirror"]["floor_segment"]) if r["has_mirror"] else np.full(len(cols), np.nan)
            for u, e in zip(cols, err):
                out_rows.append({"condition": cond, "scene": sid, "stratum": stratum(r), "variant": variant, "column": int(u),
                                 "shared": int(ok_hi[u]), "range_error": float(e),
                                 "rule": "" if ok_hi[u] else info["rule"]})
    print(cond, "done", flush=True)

with open(GEO / "geometry_columns.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
    w.writeheader()
    w.writerows(out_rows)

import pandas as pd
df = pd.DataFrame(out_rows)
lines = ["# Decoupled support: geometry check (U1 scenes, before the full run)", "",
         f"T_fit = {T:.3f}; level for pi_s = 0.05: {LO:.3f}; level for 0.5: {HI:.3f}.", "",
         "## Fallback shift (rows), from validation images not used in the pilot or U1", "",
         "| condition | images with a 0.5 column | median shift | IQR |", "|---|---|---|---|"]
for c, v in offsets.items():
    lines.append(f"| {c} | {v['n_images']} | {v['fallback_shift']:.1f} | {v['q25']:.1f} to {v['q75']:.1f} |")
lines += ["", "## Range error of column floor points (m; positive = beyond the mirror), median per scene stratum", "",
          "Shared = columns that pass the 0.5 level; low-only = columns that pass only 0.05.", "",
          "| condition | stratum | half (shared) | coupled 0.05 (shared) | decoupled 0.05 (shared) | coupled 0.05 (low-only) | decoupled 0.05 (low-only) | low-only columns per scene | low-only via fallback |",
          "|---|---|---|---|---|---|---|---|---|"]
for cond in CONDITIONS:
    for st in ["floor", "raised", "free"]:
        d = df[(df.condition == cond) & (df.stratum == st)]
        def med(variant, shared):
            x = d[(d.variant == variant) & (d.shared == shared)].range_error
            return f"{x.median():+.3f}" if len(x) and x.notna().any() else "n/a"
        lo = d[(d.variant == "decoupled_0.05") & (d.shared == 0)]
        n_sc = len(df[(df.condition == cond) & (df.stratum == st)].scene.unique()) or 1
        n_sc = {"floor": 80, "raised": 80, "free": 40}[st]
        fb = (lo.rule == "fallback").mean() if len(lo) else 0
        lines.append(f"| {cond} | {st} | {med('half', 1)} | {med('coupled_0.05', 1)} | {med('decoupled_0.05', 1)} | "
                     f"{med('coupled_0.05', 0)} | {med('decoupled_0.05', 0)} | {len(lo) / n_sc:.1f} | {fb:.0%} |")
sp = pd.DataFrame(spread, columns=["condition", "stratum", "iqr"])
lines += ["", "## Is the low-to-0.5 row offset constant within an image?", "",
          "Within-image IQR (rows) of (row at 0.05 - row at 0.5) over doubly supported columns, images with >= 5 such columns.", "",
          "| condition | images | median IQR | 90th percentile IQR |", "|---|---|---|---|"]
for cond in CONDITIONS:
    x = sp[sp.condition == cond].iqr
    lines.append(f"| {cond} | {len(x)} | {x.median():.1f} | {x.quantile(0.9):.1f} |")

# where do low-only columns sit? distance (in columns) to the nearest doubly supported column, and how far their
# low-level edge is from the line through the 0.5 contact rows (negative = above it, i.e. farther away)
from geometry.projection.floor_projection import MIN_LINE, edge_line
lines += ["", "## Where low-only columns sit (images with >= 5 doubly supported columns)", "",
          "| condition | low-only columns | median gap (columns) | share within 3 columns | low-level edge minus 0.5 line (rows): 10th / 50th / 90th pct |",
          "|---|---|---|---|---|"]
for cond in CONDITIONS:
    logits, index = load(cond)
    gaps, resid = [], []
    for sid in u1:
        l = np.asarray(logits[index[sid]], np.float32)
        ok_hi, r_hi, _ = supported_columns(l, HI)
        ok_lo, r_lo, _ = supported_columns(l, LO)
        shared, only = np.where(ok_hi)[0], np.where(ok_lo & ~ok_hi)[0]
        if len(only) == 0 or len(shared) < MIN_LINE:
            continue
        a, b = edge_line(shared.astype(float), r_hi[shared].astype(float))
        gaps += [np.abs(shared - u).min() for u in only]
        resid += [r_lo[u] - (a * u + b) for u in only]
    g, r = np.array(gaps), np.array(resid)
    lines.append(f"| {cond} | {len(g)} | {np.median(g):.0f} | {(g <= 3).mean():.0%} | "
                 + " / ".join(f"{v:+.1f}" for v in np.percentile(r, [10, 50, 90])) + " |")

# per scene: does lowering the level (coupled) move the mirror a lot?
g = df[df.stratum != "free"].groupby(["condition", "stratum", "scene", "variant"]).range_error.median().unstack("variant")
lines += ["", "## How often does lowering the level move the mirror by a lot?", "",
          "Per scene: median range error of its columns. Better / worse = abs. error at 0.05 (coupled) smaller / larger "
          "than at 0.5 by more than 0.25 m.", "",
          "| condition | stratum | scenes with a 0.5 column | abs. error > 0.5 m at 0.5 | coupled 0.05 better | coupled 0.05 worse |",
          "|---|---|---|---|---|---|"]
for cond in CONDITIONS:
    for st in ["floor", "raised"]:
        d = g.loc[(cond, st)]
        h, cp = d["half"], d["coupled_0.05"]
        k = h.notna()
        lines.append(f"| {cond} | {st} | {k.sum()} | {(h[k].abs() > 0.5).mean():.0%} | "
                     f"{(cp[k].abs() < h[k].abs() - 0.25).sum()} | {(cp[k].abs() > h[k].abs() + 0.25).sum()} |")
lines += ["", "Raised mirrors land about 0.5 m beyond the mirror at every level: the bottom edge is not on the floor.",
          "Figure: decoupled_geometry.png (experiments/U1/plot_geometry.py; the three U1 scenes with the most low-only "
          "columns in their condition and stratum, so extreme cases, not typical ones).",
          "Rejected first rule (per-image median row shift for low-only columns): geometry_check_rule1_image_shift.md."]
(GEO / "geometry_check.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

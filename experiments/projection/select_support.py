# Choose the support threshold pi_s of the corrected projection on VALIDATION data only.
#   python -m experiments.projection.select_support --run outputs/seed0
#
# Support level in logit space: level = T_fit * logit(pi_s).
# Rule, fixed before looking at the numbers:
#   take the smallest pi_s in the grid (keeps the most uncertain detections) such that
#     (i)  at most 2% of mirror-free validation images contain any supported column, and
#     (ii) for floor-contact mirrors, the median distance from the projected contact points
#          of true mirror columns to the true floor segment is at most 3 cm.
#   If no pi_s passes, use 0.5 (the same support as B3).
# Perception only: no planning is run.

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from geometry.projection.camera import Camera
from geometry.projection.floor_projection import sigmoid, support_level, supported_columns

GRID = [0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.001]
MAX_PHANTOM_IMAGES = 0.02
MAX_CONTACT_ERROR = 0.03

parser = argparse.ArgumentParser()
parser.add_argument("--run", default="outputs/seed0")
parser.add_argument("--data", default="data")
parser.add_argument("--e1-metrics", default="results/E1/e1_metrics.json")
parser.add_argument("--out", default="results/projection")
args = parser.parse_args()

run = Path(args.run)
T_fit = json.loads(Path(args.e1_metrics).read_text())[run.name]["temperature"]
ids = (run / "val_ids.txt").read_text().split()
logits = np.load(run / "val_logits.npy", mmap_mode="r")
meta = {}
with open(Path(args.data) / "metadata" / "val.jsonl") as f:
    for line in f:
        r = json.loads(line)
        meta[r["scene_id"]] = r


def seg_dist(p, a, b):
    t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * (b - a)), axis=1)


rows = []
for pi_s in GRID:
    level = support_level(T_fit, pi_s)
    phantom_images, phantom_cols, recall_hits, recall_total, extra_cols = 0, [], 0, 0, []
    errors, uncertain, supported_total = [], 0, 0
    n_free = 0
    for i, sid in enumerate(ids):
        l = np.asarray(logits[i], dtype=np.float32)
        gt = np.array(Image.open(Path(args.data) / "masks" / "val" / f"{sid}.png")) > 127
        ok, low, top = supported_columns(l, level)
        gt_cols = gt.any(axis=0)
        p = sigmoid(top[ok] / T_fit)
        uncertain += int(((p > 0.05) & (p < 0.95)).sum())
        supported_total += int(ok.sum())
        r = meta[sid]
        if not r["has_mirror"]:
            n_free += 1
            phantom_images += bool(ok.any())
            phantom_cols.append(int(ok.sum()))
            continue
        recall_hits += int((ok & gt_cols).sum())
        recall_total += int(gt_cols.sum())
        extra_cols.append(int((ok & ~gt_cols).sum()))
        if r["mirror"]["bottom_z"] == 0:
            cols = np.where(ok & gt_cols)[0]
            if len(cols):
                cam = Camera.from_metadata(r["camera"])
                pts, hits = cam.pixel_to_floor(np.stack([cols + 0.5, low[cols] + 1.0], axis=1))
                a, b = np.array(r["mirror"]["floor_segment"])
                errors.append(float(np.median(seg_dist(pts[hits], a, b))))
    rows.append({"pi_s": pi_s, "level": float(level),
                 "phantom_image_rate": phantom_images / n_free,
                 "phantom_columns_per_free_image": float(np.mean(phantom_cols)),
                 "mirror_column_recall": recall_hits / recall_total,
                 "extra_columns_per_mirror_image": float(np.mean(extra_cols)),
                 "median_contact_error_m": float(np.median(errors)),
                 "uncertain_fraction_of_supported_columns": uncertain / max(supported_total, 1)})

passing = [r for r in rows if r["phantom_image_rate"] <= MAX_PHANTOM_IMAGES
           and r["median_contact_error_m"] <= MAX_CONTACT_ERROR]
chosen = min(passing, key=lambda r: r["pi_s"]) if passing else rows[0]

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
result = {"run": run.name, "T_fit": T_fit, "rule": {"max_phantom_image_rate": MAX_PHANTOM_IMAGES,
          "max_median_contact_error_m": MAX_CONTACT_ERROR}, "grid": rows,
          "chosen_pi_s": chosen["pi_s"], "chosen_level": chosen["level"]}
(out / f"support_selection_{run.name}.json").write_text(json.dumps(result, indent=2))

lines = [f"# Support threshold selection ({run.name}, validation, T_fit = {T_fit:.3f})", "",
         "Rule fixed in advance: smallest pi_s with <= 2% of mirror-free images containing a supported column "
         "and median floor-contact error <= 3 cm.", "",
         "| pi_s | logit level | phantom images (no mirror) | phantom columns / free image | mirror-column recall | "
         "extra columns / mirror image | median contact error (m) | uncertain share of supported columns |",
         "|---|---|---|---|---|---|---|---|"]
for r in rows:
    mark = " **chosen**" if r is chosen else ""
    lines.append(f"| {r['pi_s']}{mark} | {r['level']:.2f} | {r['phantom_image_rate']:.3f} | "
                 f"{r['phantom_columns_per_free_image']:.2f} | {r['mirror_column_recall']:.4f} | "
                 f"{r['extra_columns_per_mirror_image']:.2f} | {r['median_contact_error_m']:.4f} | "
                 f"{r['uncertain_fraction_of_supported_columns']:.4f} |")
(out / f"support_selection_{run.name}.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

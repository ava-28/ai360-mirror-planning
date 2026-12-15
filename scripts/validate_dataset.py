# Sanity checks for dataset v1, plus a check that our camera model matches MuJoCo.
#   python scripts/validate_dataset.py
# Results go to results/summaries/dataset_v1_validation.json and results/figures/dataset_v1/

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from geometry.projection.camera import Camera

DATA = ROOT / "data"
FIGS = ROOT / "results" / "figures" / "dataset_v1"
OUT = ROOT / "results" / "summaries" / "dataset_v1_validation.json"
SPLITS = ["train", "val", "test", "test_heldout"]


def mirror_corners(m):
    # reflective face of the mirror box sits 1 cm in front of its centre
    c = np.array(m["center"]) + 0.01 * np.array(m["normal"])
    w = m["half_width"] * np.array(m["x_axis"])
    h = m["half_height"] * np.array(m["y_axis"])
    return np.array([c - w - h, c + w - h, c + w + h, c - w + h])


def fill_quad(uv, size=256):
    # pixels whose centre is inside the (convex) quad
    xs, ys = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
    area = sum(uv[k, 0] * uv[k - 3, 1] - uv[k - 3, 0] * uv[k, 1] for k in range(4))
    inside = np.ones((size, size), dtype=bool)
    for k in range(4):
        a, b = uv[k], uv[(k + 1) % 4]
        cross = (b[0] - a[0]) * (ys - a[1]) - (b[1] - a[1]) * (xs - a[0])
        inside &= cross * np.sign(area) >= 0
    return inside


def dist_to_segment(p, a, b):
    t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * (b - a)), axis=1)


errors = []
summary = {}
seen = set()
quad_rows = []
floor_rows = []
examples = []

for split in SPLITS:
    ids = (DATA / "splits" / f"{split}.txt").read_text().split()
    meta = {}
    with open(DATA / "metadata" / f"{split}.jsonl") as f:
        for line in f:
            r = json.loads(line)
            meta[r["scene_id"]] = r

    n_mirror = 0
    pixel_counts = []
    for sid in ids:
        if sid in seen:
            errors.append(f"{sid} appears in two splits")
        seen.add(sid)
        r = meta[sid]

        rgb = np.array(Image.open(DATA / "rgb" / split / f"{sid}.png"))
        mask_png = np.array(Image.open(DATA / "masks" / split / f"{sid}.png"))
        mask = mask_png > 127

        if rgb.shape != (256, 256, 3):
            errors.append(f"{sid}: rgb shape {rgb.shape}")
        if mask_png.shape != (256, 256) or not set(np.unique(mask_png)) <= {0, 255}:
            errors.append(f"{sid}: bad mask")
        if mask.sum() != r["mirror_pixels"]:
            errors.append(f"{sid}: {mask.sum()} mask pixels, metadata says {r['mirror_pixels']}")
        if not r["has_mirror"]:
            if mask.any():
                errors.append(f"{sid}: no mirror but mask is not empty")
            continue

        n_mirror += 1
        pixel_counts.append(int(mask.sum()))
        m = r["mirror"]
        cam = Camera.from_metadata(r["camera"])

        # 1) project the mirror corners and compare with the rendered mask
        uv, depth = cam.project(mirror_corners(m))
        if (depth <= 0).any():
            continue
        quad = fill_quad(uv)
        overlap = (quad & mask).sum()
        in_view = bool(((uv >= 0) & (uv <= 256)).all())
        quad_rows.append((overlap / mask.sum(), overlap / (quad | mask).sum(), in_view))

        # 2) back-project the lowest mirror pixel in each column onto the floor
        cols = np.where(mask.any(axis=0))[0]
        if len(cols) < 5:
            continue
        lowest = 255 - np.argmax(mask[::-1, cols], axis=0)
        pts, ok = cam.pixel_to_floor(np.stack([cols + 0.5, lowest + 1.0], axis=1))
        a, b = np.array(m["floor_segment"])
        err = np.median(dist_to_segment(pts[ok], a, b))
        # a raised mirror (bottom at height h) should overshoot by d*h/(c - h)
        d = np.linalg.norm((a + b) / 2 - cam.pos[:2])
        h, c = m["bottom_z"], cam.pos[2]
        floor_rows.append((h, err, d * h / (c - h)))

        if split == "val" and in_view and len(examples) < 8:
            examples.append((sid, uv, h))

    summary[split] = {"scenes": len(ids), "with_mirror": n_mirror,
                      "median_mirror_pixels": float(np.median(pixel_counts))}

inside = np.array([q[0] for q in quad_rows])
iou_in_view = np.array([q[1] for q in quad_rows if q[2]])
floor_rows = np.array(floor_rows)
on_floor = floor_rows[floor_rows[:, 0] == 0]
raised = floor_rows[floor_rows[:, 0] > 0]

results = {
    "splits": summary,
    "n_errors": len(errors),
    "errors": errors[:20],
    "camera": {
        "scenes_checked": len(quad_rows),
        "mask_inside_projected_quad_median": float(np.median(inside)),
        "mask_inside_projected_quad_5th_pct": float(np.percentile(inside, 5)),
        "iou_median_fully_in_view": float(np.median(iou_in_view)),
        "iou_above_0.9_fraction": float((iou_in_view > 0.9).mean()),
    },
    "floor_backprojection": {
        "floor_contact_scenes": len(on_floor),
        "floor_contact_median_error_m": float(np.median(on_floor[:, 1])),
        "floor_contact_90th_pct_error_m": float(np.percentile(on_floor[:, 1], 90)),
        "raised_scenes": len(raised),
        "raised_median_error_m": float(np.median(raised[:, 1])),
        "raised_corr_with_predicted_overshoot": float(np.corrcoef(raised[:, 1], raised[:, 2])[0, 1]),
    },
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(results, indent=2))
print(json.dumps({k: v for k, v in results.items() if k != "errors"}, indent=2))

# figures
FIGS.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(2, 4, figsize=(16, 8.4))
for ax, (sid, uv, h) in zip(axes.flat, examples):
    img = np.array(Image.open(DATA / "rgb" / "val" / f"{sid}.png")) / 255
    mask = np.array(Image.open(DATA / "masks" / "val" / f"{sid}.png")) > 127
    img[mask] = 0.5 * img[mask] + [0.5, 0, 0]
    ax.imshow(img, extent=[0, 256, 256, 0])
    q = np.vstack([uv, uv[:1]])
    ax.plot(q[:, 0], q[:, 1], color="lime", lw=1.5)
    ax.set_title(f"{sid}  bottom_z={h:.2f}", fontsize=9)
    ax.axis("off")
fig.suptitle("red = rendered mask, green = mirror corners projected with our camera model")
fig.tight_layout()
fig.savefig(FIGS / "01_camera_projection_check.png", dpi=120)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
axes[0].hist(inside, bins=40, range=(0.8, 1))
axes[0].set_xlabel("fraction of mask pixels inside projected quad")
axes[0].set_title(f"all mirror scenes (n={len(inside)})")
axes[1].hist(iou_in_view, bins=40, range=(0, 1))
axes[1].set_xlabel("IoU(projected quad, mask)")
axes[1].set_title(f"mirror fully in view (n={len(iou_in_view)}), low = occluded")
axes[2].scatter(raised[:, 2], raised[:, 1], s=6, label="raised")
axes[2].scatter(on_floor[:, 2], on_floor[:, 1], s=6, c="C2", label="on floor")
top = raised[:, 2].max()
axes[2].plot([0, top], [0, top], "k--", lw=1, label="y = x")
axes[2].set_xlabel("predicted overshoot d h / (c - h)  [m]")
axes[2].set_ylabel("median distance to true floor segment [m]")
axes[2].set_title("floor back-projection of lowest mask pixels")
axes[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIGS / "02_geometry_statistics.png", dpi=120)

if errors:
    print("errors:", errors[:10])

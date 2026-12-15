# E1: perception quality and calibration (proposal, Section 5).
# Uses the logits saved by perception/inference/predict.py.
#
#   python -m experiments.E1_detector.evaluate --runs outputs/zero_shot outputs/seed0 outputs/seed1 outputs/seed2
#
# For every run: fit one temperature on val (NLL), then report on test and test_heldout
# the segmentation metrics and the calibration metrics before / after temperature scaling,
# at pixel level and at the column level that the floor projection uses.

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from calibration.metrics.calibration_metrics import brier, column_level, ece, nll, reliability_bins, sigmoid
from calibration.temperature_scaling.temperature import fit_temperature
from geometry.projection.camera import Camera
from perception.dataset import load_masks
from perception.evaluation.seg_metrics import auroc, f_beta, iou_per_image, iou_pooled, mae, precision_recall

parser = argparse.ArgumentParser()
parser.add_argument("--runs", nargs="+", required=True)
parser.add_argument("--data", default="data")
parser.add_argument("--out", default="results/E1")
args = parser.parse_args()

out = Path(args.out)
(out / "figures").mkdir(parents=True, exist_ok=True)


def full_view_flags(split, ids):
    # a mirror is "fully in view" if all four corners project inside the image
    meta = {}
    with open(Path(args.data) / "metadata" / f"{split}.jsonl") as f:
        for line in f:
            r = json.loads(line)
            meta[r["scene_id"]] = r
    flags = []
    for sid in ids:
        m = meta[sid]["mirror"]
        if m is None:
            flags.append(False)
            continue
        c = np.array(m["center"]) + 0.01 * np.array(m["normal"])
        w = m["half_width"] * np.array(m["x_axis"])
        h = m["half_height"] * np.array(m["y_axis"])
        uv, depth = Camera.from_metadata(meta[sid]["camera"]).project(
            np.array([c - w - h, c + w - h, c + w + h, c - w + h]))
        flags.append(bool((depth > 0).all() and ((uv >= 0) & (uv <= 256)).all()))
    return np.array(flags)


def bootstrap_ci(values, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    means = [rng.choice(values, len(values)).mean() for _ in range(n)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def mean_or_nan(x):
    return float(x.mean()) if len(x) else float("nan")


def evaluate(logits, masks, T, full_view):
    raw = sigmoid(logits)
    cal = sigmoid(logits / T)
    pred = logits > 0                     # same for raw and calibrated: sigmoid(l/T) > 0.5 iff l > 0
    has_mirror = masks.any(axis=(1, 2))
    per_img = (pred & masks).sum((1, 2)) / np.maximum((pred | masks).sum((1, 2)), 1)

    r = {
        "iou_pooled": iou_pooled(pred, masks),
        "iou_mean": iou_per_image(pred, masks),
        "iou_mean_95ci": bootstrap_ci(per_img[has_mirror]),
        "iou_mean_full_view": mean_or_nan(per_img[has_mirror & full_view]),
        "iou_mean_partial_view": mean_or_nan(per_img[has_mirror & ~full_view]),
        "n_full_view": int((has_mirror & full_view).sum()),
        "n_partial_view": int((has_mirror & ~full_view).sum()),
        "precision": precision_recall(pred, masks)[0],
        "recall": precision_recall(pred, masks)[1],
        "f_beta": f_beta(pred, masks),
        "image_auroc": auroc(raw.reshape(len(raw), -1).max(1), has_mirror),
        "false_positive_images": int((pred.any(axis=(1, 2)) & ~has_mirror).sum()),
    }
    for name, p in [("raw", raw), ("cal", cal)]:
        col_p, col_y = column_level(p, masks)
        r[f"mae_{name}"] = mae(p, masks)
        r[f"pixel_nll_{name}"] = nll(p, masks)
        r[f"pixel_brier_{name}"] = brier(p, masks)
        r[f"pixel_ece_{name}"] = ece(p, masks)
        r[f"column_nll_{name}"] = nll(col_p, col_y)
        r[f"column_ece_{name}"] = ece(col_p, col_y)
    return r, raw, cal


results = {}
diagrams = {}
for run in args.runs:
    run = Path(run)
    name = run.name
    val_logits = np.load(run / "val_logits.npy").astype(np.float32)
    val_ids = (run / "val_ids.txt").read_text().split()
    ids, masks = load_masks(args.data, "val")
    keep = [ids.index(s) for s in val_ids]
    T = fit_temperature(val_logits, masks[keep])
    results[name] = {"temperature": T}
    print(f"\n{name}: fitted T = {T:.3f}")

    for split in ["test", "test_heldout"]:
        if not (run / f"{split}_logits.npy").exists():
            continue
        logits = np.load(run / f"{split}_logits.npy").astype(np.float32)
        split_ids = (run / f"{split}_ids.txt").read_text().split()
        ids, masks = load_masks(args.data, split)
        masks = masks[[ids.index(s) for s in split_ids]]
        r, raw, cal = evaluate(logits, masks, T, full_view_flags(split, split_ids))
        results[name][split] = r
        print(f"  {split:13s} IoU {r['iou_mean']:.3f}  ECE raw {r['pixel_ece_raw']:.4f} -> "
              f"cal {r['pixel_ece_cal']:.4f}  column ECE {r['column_ece_raw']:.3f} -> {r['column_ece_cal']:.3f}")
        if split == "test":
            col_raw = column_level(raw, masks)
            col_cal = column_level(cal, masks)
            diagrams[name] = [reliability_bins(raw, masks), reliability_bins(cal, masks),
                              reliability_bins(*col_raw), reliability_bins(*col_cal)]

# average the fine-tuned seeds
seeds = [k for k in results if k != "zero_shot"]
if len(seeds) > 1:
    agg = {}
    for split in ["test", "test_heldout"]:
        keys = [k for k, v in results[seeds[0]].get(split, {}).items() if isinstance(v, float)]
        agg[split] = {k: [float(np.mean([results[s][split][k] for s in seeds])),
                          float(np.std([results[s][split][k] for s in seeds]))] for k in keys}
    agg["temperature"] = [float(np.mean([results[s]["temperature"] for s in seeds])),
                          float(np.std([results[s]["temperature"] for s in seeds]))]
    results["finetuned_mean_std"] = agg

(out / "e1_metrics.json").write_text(json.dumps(results, indent=2))

# markdown table
rows = [("IoU (mean over mirror images)", "iou_mean"), ("IoU full view", "iou_mean_full_view"),
        ("IoU partial view", "iou_mean_partial_view"), ("IoU (pooled)", "iou_pooled"),
        ("precision (pooled)", "precision"), ("recall (pooled)", "recall"), ("F_beta", "f_beta"), ("image AUROC", "image_auroc"),
        ("MAE raw / cal", ("mae_raw", "mae_cal")),
        ("pixel NLL raw / cal", ("pixel_nll_raw", "pixel_nll_cal")),
        ("pixel Brier raw / cal", ("pixel_brier_raw", "pixel_brier_cal")),
        ("pixel ECE raw / cal", ("pixel_ece_raw", "pixel_ece_cal")),
        ("column NLL raw / cal", ("column_nll_raw", "column_nll_cal")),
        ("column ECE raw / cal", ("column_ece_raw", "column_ece_cal"))]
lines = ["# E1 results", ""]
for split in ["test", "test_heldout"]:
    names = [n for n in results if n != "finetuned_mean_std" and split in results[n]]
    if not names:
        continue
    lines += [f"## {split}", "", "| metric | " + " | ".join(names) + " |",
              "|---|" + "---|" * len(names)]
    lines.append("| temperature T | " + " | ".join(f"{results[n]['temperature']:.3f}" for n in names) + " |")
    for label, key in rows:
        if isinstance(key, tuple):
            cells = [f"{results[n][split][key[0]]:.4f} / {results[n][split][key[1]]:.4f}" for n in names]
        else:
            cells = [f"{results[n][split][key]:.4f}" for n in names]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("")
(out / "e1_table.md").write_text("\n".join(lines))
print("\n" + "\n".join(lines))

# reliability diagrams on test
if diagrams:
    fig, axes = plt.subplots(len(diagrams), 4, figsize=(16, 4 * len(diagrams)), squeeze=False)
    titles = ["pixel, raw", "pixel, temperature-scaled", "column, raw", "column, temperature-scaled"]
    for row, (name, bins) in zip(axes, diagrams.items()):
        for ax, (conf, freq, count), title in zip(row, bins, titles):
            used = count > 0
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            ax.bar(conf[used], freq[used], width=1 / 15, alpha=0.6, edgecolor="k")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_title(f"{name}: {title}", fontsize=10)
            ax.set_xlabel("predicted P(mirror)")
            ax.set_ylabel("observed frequency")
    fig.tight_layout()
    fig.savefig(out / "figures" / "reliability_test.png", dpi=120)
print(f"\nsaved to {out}")

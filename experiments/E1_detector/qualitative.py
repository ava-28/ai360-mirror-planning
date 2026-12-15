# Side-by-side examples on test: RGB, ground truth, and P(mirror) from each run.
#   python -m experiments.E1_detector.qualitative --runs outputs/zero_shot outputs/seed0
# Picks the same scenes every time: the first 6 test scenes with a mirror and the first 2 without.

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--runs", nargs="+", required=True)
parser.add_argument("--data", default="data")
parser.add_argument("--split", default="test")
parser.add_argument("--out", default="results/E1/figures/qualitative_test.png")
args = parser.parse_args()

data = Path(args.data)
with open(data / "metadata" / f"{args.split}.jsonl") as f:
    meta = [json.loads(line) for line in f]
with_mirror = [r for r in meta if r["has_mirror"]][:6]
without = [r for r in meta if not r["has_mirror"]][:2]
scenes = with_mirror + without

runs = []
for run in args.runs:
    ids = (Path(run) / f"{args.split}_ids.txt").read_text().split()
    logits = np.load(Path(run) / f"{args.split}_logits.npy", mmap_mode="r")
    runs.append((Path(run).name, {sid: i for i, sid in enumerate(ids)}, logits))

cols = 2 + len(runs)
fig, axes = plt.subplots(len(scenes), cols, figsize=(2.6 * cols, 2.6 * len(scenes)))
for row, r in zip(axes, scenes):
    sid = r["scene_id"]
    rgb = np.array(Image.open(data / "rgb" / args.split / f"{sid}.png"))
    gt = np.array(Image.open(data / "masks" / args.split / f"{sid}.png")) > 127
    row[0].imshow(rgb)
    label = "no mirror" if not r["has_mirror"] else f"bottom_z={r['mirror'].get('bottom_z', 0):.2f}"
    row[0].set_title(f"{sid}\n{label}", fontsize=8)
    row[1].imshow(gt, cmap="gray", vmin=0, vmax=1)
    row[1].set_title("ground truth", fontsize=8)
    for ax, (name, index, logits) in zip(row[2:], runs):
        p = 1 / (1 + np.exp(-np.asarray(logits[index[sid]], dtype=np.float32)))
        ax.imshow(p, cmap="magma", vmin=0, vmax=1)
        inter, union = ((p > 0.5) & gt).sum(), ((p > 0.5) | gt).sum()
        iou = f"IoU {inter / union:.2f}" if gt.any() else f"max p {p.max():.2f}"
        ax.set_title(f"{name}  {iou}", fontsize=8)
    for ax in row:
        ax.axis("off")
fig.tight_layout()
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.out, dpi=110)
print("saved", args.out)

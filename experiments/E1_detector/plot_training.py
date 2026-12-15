# Training / validation curves from each run's history.csv.
#   python -m experiments.E1_detector.plot_training --runs checkpoints/segformer_seed0 checkpoints/segformer_seed1 ...

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--runs", nargs="+", required=True)
parser.add_argument("--out", default="results/E1/figures/training_curves.png")
args = parser.parse_args()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for i, run in enumerate(args.runs):
    with open(Path(run) / "history.csv") as f:
        rows = list(csv.DictReader(f))
    epoch = [int(r["epoch"]) for r in rows]
    name = Path(run).name
    axes[0].plot(epoch, [float(r["train_loss"]) for r in rows], color=f"C{i}", label=f"{name} train")
    axes[0].plot(epoch, [float(r["val_loss"]) for r in rows], color=f"C{i}", ls="--", label=f"{name} val")
    axes[1].plot(epoch, [float(r["val_iou"]) for r in rows], color=f"C{i}", label=name)

axes[0].set_xlabel("epoch")
axes[0].set_ylabel("cross-entropy (per pixel)")
axes[0].set_yscale("log")
axes[0].set_title("training and validation loss")
axes[0].legend(fontsize=7)
axes[1].set_xlabel("epoch")
axes[1].set_ylabel("validation IoU (pooled, threshold 0.5)")
axes[1].set_title("validation IoU")
axes[1].legend(fontsize=7)
fig.tight_layout()
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.out, dpi=130)
print("saved", args.out)

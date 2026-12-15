# Fine-tune SegFormer-B0 (ADE20K weights) as a binary mirror segmenter.
# Settings from the proposal: AdamW, lr 6e-5, 20 epochs, cross-entropy.
#
#   python -m perception.training.train --data data --out checkpoints/segformer_seed0 --seed 0
#
# Keeps the checkpoint with the best validation IoU (test data is never touched here).

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from perception.dataset import MirrorDataset
from perception.models.segformer import load_for_finetuning, upsampled_logits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="use only this many train images (debugging)")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    hardware = torch.cuda.get_device_name(0) if device == "cuda" else device
    print("device:", hardware)
    run_start = time.time()

    train_set = MirrorDataset(args.data, "train")
    val_set = MirrorDataset(args.data, "val")
    if args.limit:
        train_set.ids = train_set.ids[:args.limit]
        val_set.ids = val_set.ids[:max(args.limit // 4, 4)]

    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, generator=g,
                              num_workers=args.workers, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=32, num_workers=args.workers)

    model = load_for_finetuning().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "history.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["epoch", "train_loss", "val_loss", "val_iou", "seconds"])

    best_iou = -1
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", enabled=use_amp):
                loss = F.cross_entropy(upsampled_logits(model, x), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
        train_loss = total / len(train_loader)

        # validation: pixel NLL and pooled IoU at threshold 0.5
        model.eval()
        val_loss, inter, union = 0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = upsampled_logits(model, x).float()
                val_loss += F.cross_entropy(logits, y, reduction="sum").item()
                pred = logits.argmax(1) == 1
                inter += (pred & (y == 1)).sum().item()
                union += (pred | (y == 1)).sum().item()
        val_loss /= len(val_set) * y.shape[-1] * y.shape[-2]
        val_iou = inter / max(union, 1)

        secs = time.time() - t0
        writer.writerow([epoch, f"{train_loss:.5f}", f"{val_loss:.5f}", f"{val_iou:.4f}", f"{secs:.0f}"])
        log.flush()
        print(f"epoch {epoch:2d}  train {train_loss:.4f}  val {val_loss:.4f}  val IoU {val_iou:.4f}  ({secs:.0f}s)")

        if val_iou > best_iou:
            best_iou, best_epoch = val_iou, epoch
            model.save_pretrained(out / "best")
            (out / "best" / "epoch.txt").write_text(f"{epoch}\n{val_iou:.4f}\n")

    info = {"hardware": hardware, "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
            "optimizer": "AdamW (torch defaults, weight decay 0.01)", "mixed_precision": use_amp,
            "seed": args.seed, "train_images": len(train_set), "val_images": len(val_set),
            "parameters": sum(p.numel() for p in model.parameters()),
            "best_epoch": best_epoch, "best_val_iou": best_iou,
            "total_minutes": (time.time() - run_start) / 60}
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    print(f"best val IoU {best_iou:.4f} (epoch {best_epoch}), {info['total_minutes']:.1f} min, saved to {out / 'best'}")


# the guard matters on macOS, where DataLoader workers re-import this file
if __name__ == "__main__":
    main()

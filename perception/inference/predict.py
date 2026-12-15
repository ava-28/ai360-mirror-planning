# Save per-pixel mirror logits for whole splits, so calibration and evaluation
# can run later without a GPU.
#
#   python -m perception.inference.predict --model zero_shot --out outputs/zero_shot
#   python -m perception.inference.predict --model checkpoints/segformer_seed0/best --out outputs/seed0
#
# Writes <out>/<split>_logits.npy (float16, N x 256 x 256) and <out>/<split>_ids.txt

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import SegformerForSemanticSegmentation

from perception.dataset import MirrorDataset
from perception.models.segformer import load_zero_shot, mirror_logit

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="'zero_shot' or a fine-tuned checkpoint folder")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", required=True)
    parser.add_argument("--splits", nargs="+", default=["val", "test", "test_heldout"])
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    zero_shot = args.model == "zero_shot"
    model = load_zero_shot() if zero_shot else SegformerForSemanticSegmentation.from_pretrained(args.model)
    model.to(device).eval()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        ds = MirrorDataset(args.data, split)
        if args.limit:
            ds.ids = ds.ids[:args.limit]
        chunks = []
        with torch.no_grad():
            for x, _ in DataLoader(ds, batch_size=32, num_workers=2):
                chunks.append(mirror_logit(model, x.to(device), zero_shot).cpu().numpy().astype(np.float16))
        logits = np.concatenate(chunks)
        np.save(out / f"{split}_logits.npy", logits)
        (out / f"{split}_ids.txt").write_text("\n".join(ds.ids) + "\n")
        print(f"{split}: {logits.shape} -> {out}")


# the guard matters on macOS, where DataLoader workers re-import this file
if __name__ == "__main__":
    main()

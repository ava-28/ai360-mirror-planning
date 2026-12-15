# Detector logits for the frozen held-out scenes (results/heldout_freeze/scenes.txt), inference only.
#   python -m experiments.heldout.test_logits --cond noise_0.05
# Same detector, preprocessing and corruptions as the validation audit (experiments/E1_detector/uncertainty_audit.py):
# the noise for test image k uses seed k, k = its position in data/splits/test.txt. Nothing is scored here.
# Writes outputs/heldout_seed0/<cond>/{test_logits.npy, test_ids.txt}; refuses to overwrite.
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from perception.corruptions import corrupt

parser = argparse.ArgumentParser()
parser.add_argument("--cond", required=True, choices=["clean", "noise_0.05", "blur_2"])
args = parser.parse_args()

frozen = json.loads(Path("results/heldout_freeze/frozen.json").read_text())
scenes = Path("results/heldout_freeze/scenes.txt").read_text().split()
split = Path("data/splits/test.txt").read_text().split()
position = {s: k for k, s in enumerate(split)}
out = Path("outputs/heldout_seed0") / args.cond
if (out / "test_logits.npy").exists():
    raise SystemExit(f"{out} already has logits")

import torch
from transformers import SegformerForSemanticSegmentation

from perception.dataset import MEAN, STD
from perception.models.segformer import mirror_logit

torch.manual_seed(0)
model = SegformerForSemanticSegmentation.from_pretrained(frozen["detector"]["checkpoint"]).eval()
logits = np.zeros((len(scenes), 256, 256), dtype=np.float32)
for start in range(0, len(scenes), 32):
    batch = []
    for s in scenes[start:start + 32]:
        img = np.asarray(Image.open(f"data/rgb/test/{s}.png"), dtype=np.float32) / 255
        img = corrupt(img, args.cond, seed=position[s])
        batch.append(((img - MEAN) / STD).transpose(2, 0, 1))
    with torch.no_grad():
        logits[start:start + len(batch)] = mirror_logit(model, torch.from_numpy(np.stack(batch).astype(np.float32))).numpy()
    print(f"  {min(start + 32, len(scenes))}/{len(scenes)}", flush=True)

out.mkdir(parents=True, exist_ok=True)
np.save(out / "test_logits.npy", logits.astype(np.float16))
(out / "test_ids.txt").write_text("\n".join(scenes) + "\n")
if args.cond == "clean":
    # consistency with the E1 test logits (computed earlier, possibly on another device)
    old = np.load("outputs/seed0/test_logits.npy", mmap_mode="r")
    old_ids = Path("outputs/seed0/test_ids.txt").read_text().split()
    idx = [old_ids.index(s) for s in scenes]
    diff = float(np.abs(logits - np.asarray(old[idx], dtype=np.float32)).max())
    (out / "check.json").write_text(json.dumps({"max_abs_diff_vs_E1_test_logits": diff}))
    print("max |logit difference| vs E1 test logits:", diff)
print("saved", out)

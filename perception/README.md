# Perception (E1)

SegFormer-B0 with ADE20K weights (`nvidia/segformer-b0-finetuned-ade-512-512`, 3.75M parameters).

| File | What it does |
|---|---|
| `dataset.py` | Loads `data/rgb/<split>` and `data/masks/<split>`, ImageNet normalisation |
| `models/segformer.py` | Zero-shot model, fine-tuning model (2-class head), per-pixel mirror logit |
| `training/train.py` | Fine-tuning: AdamW, lr 6e-5, 20 epochs, cross-entropy; keeps best val IoU |
| `inference/predict.py` | Saves mirror logits for val / test / test_heldout as float16 `.npy` |
| `evaluation/seg_metrics.py` | IoU, F_beta (beta^2 = 0.3), MAE, image-level AUROC |

Calibration code is in `calibration/` (temperature scaling, NLL / Brier / ECE, reliability bins). The E1 script is `experiments/E1_detector/evaluate.py`.

## Running

On Colab (recommended): `notebooks/E1_segformer_colab.ipynb`, after `bash scripts/pack_for_colab.sh` and uploading the zip to Drive.

Locally (CPU / Apple MPS) the same commands work after `pip install torch transformers`:

```bash
python -m perception.inference.predict --model zero_shot --out outputs/zero_shot
python -m perception.training.train --seed 0 --out checkpoints/segformer_seed0
python -m perception.inference.predict --model checkpoints/segformer_seed0/best --out outputs/seed0
python -m experiments.E1_detector.evaluate --runs outputs/zero_shot outputs/seed0
```

## Choices worth stating in the report

- Mirror logit. Fine-tuned: l = z_mirror - z_background, so sigmoid(l) is the 2-class softmax. Zero-shot: l = z_27 - logsumexp(other 149 classes), the log-odds of "mirror" against everything else in ADE20K.
- Logits are upsampled from 64x64 to 256x256 (bilinear) before the loss and before sigmoid.
- Images go in at 256x256 for both models (the ADE20K model was trained at 512).
- No data augmentation (the proposal does not specify any).
- Checkpoint selection and the temperature both use val only. Test and test_heldout are only read by the E1 script.
- Temperature: one scalar per model, fitted by minimising pixel NLL on val (Newton on 1/T; NLL is convex in 1/T). Thresholding at 0.5 does not depend on T, so IoU and F_beta are the same before and after scaling.
- "Full view" = all 4 mirror corners project inside the image (using `geometry/projection/camera.py`).

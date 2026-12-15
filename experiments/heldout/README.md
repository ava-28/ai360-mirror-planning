# Held-out evaluation

Follows `results/heldout_freeze/FROZEN.md` exactly; nothing here changes the frozen choices.

1. `test_logits.py`: detector logits for the 394 frozen test scenes (clean, noise_0.05, blur_2), inference only,
   same corruption rule as validation. Computed 2026-12-11 on CPU (Linux); clean logits differ from the E1 test logits
   by at most 0.0078 (`outputs/heldout_seed0/clean/check.json`), the same size as the CPU/GPU difference on validation.
2. `run_heldout.py` (launched by `scripts/run_heldout.sh`): 40 planning runs; refuses to start if a frozen file changed.
3. `analyze_heldout.py`: written before any held-out run; same estimator as U1, Holm over the two primary comparisons.

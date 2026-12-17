# Equivalence of experiments/confirm/core.py with the frozen run_e2.py, checked against stored held-out runs
# (noise_0.05, lambda 1, the five confirmatory methods). Read-only: compares, writes nothing.
#   python -m pytest experiments/confirm/test_core.py -q      (or python -m experiments.confirm.test_core N)
import json
import sys
from pathlib import Path

import numpy as np

from experiments.confirm.private_artifacts import skip_module_if_public

skip_module_if_public(["results/heldout_freeze/frozen.json", "results/heldout_freeze/scenes.txt",
                       "results/heldout/runs", "outputs/heldout_seed0/noise_0.05/test_logits.npy",
                       "outputs/heldout_seed0/noise_0.05/test_ids.txt"],
                      "experiments/confirm/test_core.py")

from experiments.confirm import core  # noqa: E402

RUNS = Path("results/heldout/runs")
FROZEN = json.loads(Path("results/heldout_freeze/frozen.json").read_text())
SCENES = Path("results/heldout_freeze/scenes.txt").read_text().split()
METHODS = ["B1", "M2A@0.5", "B3A@0.5", "M2D@0.05", "B3D@0.05"]


def run_dir(method):
    if method == "B1":
        return RUNS / "none" / "B1" / "lam0_steps500"
    return RUNS / "noise_0.05" / method.replace("@", "_pi") / "lam1_steps500"


def check(positions):
    meta = {}
    with open("data/metadata/test.jsonl") as f:
        for line in f:
            r = json.loads(line)
            meta[r["scene_id"]] = r
    ids = Path("outputs/heldout_seed0/noise_0.05/test_ids.txt").read_text().split()
    logits = np.load("outputs/heldout_seed0/noise_0.05/test_logits.npy", mmap_mode="r")
    stored = {m: np.load(run_dir(m) / "trajectories.npz") for m in METHODS}
    T = FROZEN["detector"]["temperature"]
    shift = FROZEN["decoupled_fallback_shift"]["noise_0.05"]
    worst = 0.0
    for k in positions:
        sid = SCENES[k]
        raw = np.asarray(logits[ids.index(sid)], dtype=np.float32)
        res, _ = core.plan_scene(meta[sid], raw, k, METHODS, 1.0, T, shift)
        for m in METHODS:
            ref = stored[m][f"{sid}/{m}"]
            worst = max(worst, float(np.abs(ref - res[m]["tau"]).max()))
    return worst


def test_identical_to_stored_heldout_runs():
    # mirror scenes of both strata and mirror-free scenes, spread over the list
    assert check([0, 1, 2, 57, 200, 393]) == 0.0


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    pos = np.linspace(0, len(SCENES) - 1, n).astype(int)
    print("max |difference| over", n, "scenes x 5 methods:", check(pos))

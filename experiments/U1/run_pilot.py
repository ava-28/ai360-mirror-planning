# U1 pilot driver (design: experiments/U1/DESIGN.md).
#   python -m experiments.U1.run_pilot --list            show what is left
#   python -m experiments.U1.run_pilot --jobs 4          run everything that is left, 4 processes at a time
#   python -m experiments.U1.run_pilot --jobs 4 --max-runs 8
# Each run is one (condition, method, lambda, steps) on the same 24 validation scenes. Finished runs
# (with a summary.json) are skipped, so the driver can be stopped and restarted.

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

OUT = Path("results/U1_pilot")
LOGITS = Path("outputs/audit_seed0")
CONDITIONS = ["clean", "noise_0.05", "blur_2", "blur_4"]
METHODS = ["B3A@0.5", "M2A@0.5", "M1A@0.5", "B3A@0.05", "M2A@0.05"]
LAMBDAS = [0.3, 1, 3, 10]

parser = argparse.ArgumentParser()
parser.add_argument("--jobs", type=int, default=4)
parser.add_argument("--max-runs", type=int, default=0)
parser.add_argument("--list", action="store_true")
args = parser.parse_args()


def make_scene_list():
    path = OUT / "scenes.txt"
    if not path.exists():
        rows = [json.loads(l) for l in open("data/metadata/val.jsonl")]
        floor = [r["scene_id"] for r in rows if r["has_mirror"] and r["mirror"]["bottom_z"] == 0][:8]
        raised = [r["scene_id"] for r in rows if r["has_mirror"] and r["mirror"]["bottom_z"] > 0][:8]
        free = [r["scene_id"] for r in rows if not r["has_mirror"]][:8]
        OUT.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(floor + raised + free) + "\n")
    return path


def all_runs():
    runs = [("none", "B1", 0.0, 500), ("none", "B1", 0.0, 1000)]   # B1 at both step counts (baseline for path excess)
    for lam in LAMBDAS:
        runs += [("clean", "B0", lam, 500), ("clean", "B2", lam, 500)]
    for cond in CONDITIONS:
        for m in METHODS:
            for lam in LAMBDAS:
                runs.append((cond, m, lam, 500))
    for m in ["B3A@0.5", "M2A@0.5", "M2A@0.05"]:          # discretization check
        for lam in [1, 3]:
            runs.append(("blur_2", m, lam, 1000))
    return runs


def run_dir(cond, method, lam, steps):
    return OUT / "runs" / cond / method.replace("@", "_pi") / f"lam{lam:g}_steps{steps}"


def command(cond, method, lam, steps, scenes, T_fit):
    detector = LOGITS / (cond if cond != "none" else "clean")
    return [sys.executable, "-m", "experiments.E2_baselines.run_e2", "--split", "val", "--scenes-file", str(scenes),
            "--methods", method, "--lam", str(lam), "--steps", str(steps), "--detector", str(detector),
            "--det-temperature", str(T_fit), "--save-trajectories", "--out", str(run_dir(cond, method, lam, steps))]


scenes = make_scene_list()
T_fit = json.loads(Path("results/E1/e1_metrics.json").read_text())["seed0"]["temperature"]
todo = [r for r in all_runs() if not (run_dir(*r) / "summary.json").exists()]
print(f"{len(all_runs())} runs in the pilot, {len(todo)} left")
if args.list:
    sys.exit()
if args.max_runs:
    todo = todo[:args.max_runs]

env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           VECLIB_MAXIMUM_THREADS="1")
running = []
t0 = time.time()
while todo or running:
    while todo and len(running) < args.jobs:
        r = todo.pop(0)
        log = run_dir(*r).parent / f"{run_dir(*r).name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        running.append((r, subprocess.Popen(command(*r, scenes, T_fit), env=env, stdout=open(log, "w"),
                                            stderr=subprocess.STDOUT)))
    time.sleep(1)
    for item in running[:]:
        r, proc = item
        if proc.poll() is not None:
            running.remove(item)
            status = "ok" if proc.returncode == 0 else f"FAILED ({proc.returncode})"
            print(f"{time.time() - t0:6.0f}s  {status}  {r}", flush=True)

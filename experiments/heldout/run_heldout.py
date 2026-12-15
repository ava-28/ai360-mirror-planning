# Held-out evaluation, exactly as frozen in results/heldout_freeze/FROZEN.md (frozen.json).
#   python -m experiments.heldout.run_heldout --list
#   python -m experiments.heldout.run_heldout --jobs 4
# 40 runs on the 394 frozen test scenes: B1, B0 at lambda 0.5/1/2, and the four frozen methods at lambda 0.5/1/2
# on noise_0.05, blur_2 and clean. Refuses to start if any frozen file changed. Finished runs are skipped.
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

OUT = Path("results/heldout")
FREEZE = Path("results/heldout_freeze")
LOGITS = Path("outputs/heldout_seed0")

parser = argparse.ArgumentParser()
parser.add_argument("--jobs", type=int, default=4)
parser.add_argument("--list", action="store_true")
args = parser.parse_args()


def sha(path):
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


frozen = json.loads((FREEZE / "frozen.json").read_text())
changed = [p for p, s in frozen["code_sha256"].items() if not Path(p).exists() or sha(p) != s]
if changed or sha(FREEZE / "scenes.txt") != frozen["scenes_sha256"] or \
        sha(frozen["detector"]["checkpoint"] + "/model.safetensors") != frozen["detector"]["sha256"]:
    raise SystemExit(f"frozen files changed, not running: {changed}")

scenes = FREEZE / "scenes.txt"
T = frozen["detector"]["temperature"]
lams = frozen["lambda_grid"]
methods = [frozen["methods"]["main"]] + frozen["methods"]["baselines"]


def all_runs():
    runs = [("none", "B1", 0.0)] + [("none", "B0", l) for l in lams]
    for cond in ["noise_0.05", "blur_2", "clean"]:          # primary condition first
        runs += [(cond, m, l) for m in methods for l in lams]
    return runs


def run_dir(cond, method, lam):
    return OUT / "runs" / cond / method.replace("@", "_pi") / f"lam{lam:g}_steps500"


def command(cond, method, lam):
    det = LOGITS / (cond if cond != "none" else "clean")
    cmd = [sys.executable, "-m", "experiments.E2_baselines.run_e2", "--split", "test", "--scenes-file", str(scenes),
           "--methods", method, "--lam", str(lam), "--steps", str(frozen["sampler"]["steps"]),
           "--samples", str(frozen["sampler"]["paths_per_scene"]), "--detector", str(det), "--det-temperature", str(T),
           "--save-trajectories", "--out", str(run_dir(cond, method, lam))]
    if method.split("@")[0].endswith("D"):
        cmd += ["--decoupled-shift", str(frozen["decoupled_fallback_shift"][cond])]
    return cmd


runs = all_runs()
todo = [r for r in runs if not (run_dir(*r) / "summary.json").exists()]
print(f"{len(runs)} held-out runs, {len(todo)} left", flush=True)
if args.list:
    sys.exit()
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "config.json").write_text(json.dumps({"frozen": str(FREEZE / "frozen.json"), "python": sys.executable,
                                             "commands": {str(run_dir(*r)): command(*r) for r in runs}}, indent=1))
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
running, done, t0 = [], 0, time.time()
while todo or running:
    while todo and len(running) < args.jobs:
        r = todo.pop(0)
        d = run_dir(*r)
        if d.exists():                       # left over from a stopped run: keep it, but out of the way
            k = 1
            while d.with_name(f"{d.name}.partial{k}").exists():
                k += 1
            d.rename(d.with_name(f"{d.name}.partial{k}"))
        log = d.parent / f"{d.name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        running.append((r, subprocess.Popen(command(*r), env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)))
    time.sleep(2)
    for item in running[:]:
        r, proc = item
        if proc.poll() is not None:
            running.remove(item)
            done += 1
            status = "ok" if proc.returncode == 0 else f"FAILED ({proc.returncode})"
            print(f"{time.strftime('%H:%M:%S')}  {(time.time() - t0) / 60:6.1f} min  {done}  {status}  {r}", flush=True)
print("all done", flush=True)

# Full U1 driver (design: experiments/U1/DESIGN.md, section "Full U1").
#   python -m experiments.U1.run_u1 --list            show what is left
#   python -m experiments.U1.run_u1 --jobs 4          run everything that is left, 4 processes at a time
# Each run is one (condition, method, lambda, steps) on the same 200 validation scenes. Finished runs
# (with a summary.json) are skipped, so the driver can be stopped and restarted. A run that was stopped half way
# has no summary.json; its folder is moved aside to <name>.partial<k> before it is started again.
import argparse
import json
import os
import subprocess
import sys
import time

from experiments.U1.u1_config import CHECK_1000, CONDITIONS, LAMBDAS, LOGITS, M1_EXTRA, METHODS, OUT, make_scene_list, t_fit

parser = argparse.ArgumentParser()
parser.add_argument("--jobs", type=int, default=4)
parser.add_argument("--max-runs", type=int, default=0)
parser.add_argument("--list", action="store_true")
args = parser.parse_args()


def all_runs():
    runs = [("none", "B1", 0.0, 500), ("none", "B1", 0.0, 1000)]
    # primary conditions first, so a stopped run still leaves the primary tests complete
    for cond in ["blur_2", "noise_0.05", "clean", "blur_4"]:
        for m in METHODS:
            for lam in LAMBDAS + (M1_EXTRA if m.startswith("M1") else []):
                runs.append((cond, m, lam, 500))
    runs += [("none", "B0", lam, 500) for lam in LAMBDAS]
    runs += [(cond, m, lam, 1000) for cond, m, lam in CHECK_1000]
    assert {r[0] for r in runs} - {"none"} == set(CONDITIONS)
    return runs


def run_dir(cond, method, lam, steps):
    return OUT / "runs" / cond / method.replace("@", "_pi") / f"lam{lam:g}_steps{steps}"


def command(cond, method, lam, steps, scenes, T, shifts):
    detector = LOGITS / (cond if cond != "none" else "clean")
    cmd = [sys.executable, "-m", "experiments.E2_baselines.run_e2", "--split", "val", "--scenes-file", str(scenes),
           "--methods", method, "--lam", str(lam), "--steps", str(steps), "--detector", str(detector),
           "--det-temperature", str(T), "--save-trajectories", "--out", str(run_dir(cond, method, lam, steps))]
    if method.split("@")[0].endswith("D"):
        cmd += ["--decoupled-shift", str(shifts[cond]["fallback_shift"])]
    return cmd


make_scene_list()
scenes = OUT / "scenes.txt"
T = t_fit()
shifts = json.loads((OUT / "geometry" / "decoupled_offsets.json").read_text())["conditions"]
runs = all_runs()
todo = [r for r in runs if not (run_dir(*r) / "summary.json").exists()]
print(f"{len(runs)} runs in U1, {len(todo)} left", flush=True)
if args.list:
    sys.exit()
if args.max_runs:
    todo = todo[:args.max_runs]

# record the exact configuration of this launch
(OUT / "config.json").write_text(json.dumps({"scenes": str(scenes), "T_fit": T, "fallback_shifts": shifts,
                                             "runs": [list(r) for r in runs], "python": sys.executable,
                                             "commands": {str(run_dir(*r)): command(*r, scenes, T, shifts) for r in runs}},
                                            indent=1))
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           VECLIB_MAXIMUM_THREADS="1")
running = []
t0 = time.time()
done = 0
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
        running.append((r, subprocess.Popen(command(*r, scenes, T, shifts), env=env, stdout=open(log, "w"),
                                            stderr=subprocess.STDOUT)))
    time.sleep(2)
    for item in running[:]:
        r, proc = item
        if proc.poll() is not None:
            running.remove(item)
            done += 1
            status = "ok" if proc.returncode == 0 else f"FAILED ({proc.returncode})"
            print(f"{time.strftime('%H:%M:%S')}  {(time.time() - t0) / 60:6.1f} min  {done}  {status}  {r}", flush=True)
print("all done", flush=True)

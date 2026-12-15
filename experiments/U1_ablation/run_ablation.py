# Runs the ablation with the production sampler. Every finished job is one file, so it can be stopped and restarted.
#   python -m experiments.U1_ablation.run_ablation --worker 0 --of 4 --budget 160
# Jobs: (kind, scene, arm, lambda, steps, seed). Files: results/U1_ablation/runs/<kind>/<scene>_<arm>_lam.._steps.._seed...npy
import argparse
import os
import time

import numpy as np

from experiments.U1_ablation.common import ARMS, BINARY_WINS, FIVE, LAMBDAS, OUT, alphas, cell_values, cells, eligible, seed_of
from guidance.method_2_pixel_uncertainty.log_survival import log_survival_grad
from planning.integration.guided_planner import sample
from trajectory_planner.prior import make_prior


def jobs():
    out = [("main", s, "none", 0, 500, seed_of(s)) for s in eligible]
    ten = FIVE + BINARY_WINS
    for steps, seeds in [(1000, [0]), (500, [1, 2, 3, 4])]:
        for s in ten:
            for j in seeds:
                out += [("check", s, a, lam, steps, seed_of(s) + 1000 * j) for a, lam in [("none", 0)] + [(a, 1) for a in ARMS]]
    for lam in [1, 0.5, 2]:
        for s in eligible:
            out += [("main", s, a, lam, 500, seed_of(s)) for a in ARMS]
    return out


def path_of(job):
    kind, s, a, lam, steps, seed = job
    return OUT / "runs" / kind / f"{s}_{a}_lam{lam:g}_steps{steps}_seed{seed}.npy"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--of", type=int, default=1)
    parser.add_argument("--budget", type=float, default=1e9, help="seconds; no new job starts after this")
    args = parser.parse_args()
    t0 = time.time()
    todo = [j for j in jobs() if not path_of(j).exists()]
    prior, alpha = make_prior(), alphas()
    done, last = 0, 0.0
    cache = (None, None)
    for k, job in enumerate(todo):
        if k % args.of != args.worker:
            continue
        if time.time() - t0 + last > args.budget:
            break
        t1 = time.time()
        kind, s, a, lam, steps, seed = job
        grad = None
        if a != "none":
            if cache[0] != s:
                cache = (s, cells(s))
            c, p, log1mp = cache[1]
            if len(p):
                v = cell_values(a, p, log1mp, alpha[s])
                grad = lambda tau: log_survival_grad(tau, c, v)
        tau = sample(prior, grad, lam if grad else 0.0, n=16, n_steps=steps, seed=seed)
        f = path_of(job)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".tmp{os.getpid()}.npy")
        np.save(tmp, tau.astype(np.float32))
        os.replace(tmp, f)
        done += 1
        last = max(last * 0.9, time.time() - t1)
    print(f"worker {args.worker}: {done} done, {len(todo)} were left at the start", flush=True)

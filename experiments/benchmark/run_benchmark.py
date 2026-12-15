# Controlled timing of the planning methods (design: experiments/U1_ablation/DESIGN.md, "Benchmark").
#   python -m experiments.benchmark.run_benchmark plan --budget 150     one process, can be stopped and restarted
#   python -m experiments.benchmark.run_benchmark verify                timed sampler = production sampler?
#   python -m experiments.benchmark.run_benchmark detector              detector on one image at a time (needs torch)
#   python -m experiments.benchmark.run_benchmark memory                peak memory of a fresh process per method
# Set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1. Results: results/benchmark/
import argparse
import csv
import json
import platform
import resource
import subprocess
import sys
import time

import numpy as np

from experiments.U1_ablation.common import COND, HI, LO, SHIFT, T, U1, _index, _logits, meta, scenes
from geometry.projection.camera import Camera
from geometry.projection.floor_projection import decoupled_map, supported_map
from guidance.method_2_pixel_uncertainty.log_survival import log_survival_grad, support_cells
from planning.integration.guided_planner import sample
from trajectory_planner import trajectory as tr
from trajectory_planner.diffusion import T_MIN, beta
from trajectory_planner.prior import make_prior
from trajectory_planner.score import score, tweedie, tweedie_vjp

from pathlib import Path

OUT = Path("results/benchmark")
METHODS = ["B1", "B3A@0.5", "M2A@0.5", "B3D@0.05", "M2D@0.05"]
REPEATS, STEPS, N = 5, 500, 16
now = time.perf_counter


def pick_scenes():
    rows = list(csv.DictReader(open(U1 / "runs" / COND / "B3D_pi0.05/lam1_steps500/columns.csv")))
    n = sorted((int(r["n_cells"]), r["scene"]) for r in rows if int(r["n_cells"]) > 0)
    return [x[1] for third in np.array_split(np.array(n, dtype=object), 3) for x in third[np.linspace(0, len(third) - 1, 8).round().astype(int)]]


def timed_sample(prior, grad, lam, seed):
    # planning/integration/guided_planner.sample with a clock around its parts
    rng = np.random.default_rng(seed)
    dt = (1.0 - T_MIN) / STEPS
    x = rng.standard_normal((N, prior.means.shape[1]))
    t_prior = t_grad = 0.0
    for i in range(STEPS):
        t = 1.0 - i * dt
        a = now()
        s = score(x, t, prior)
        t_prior += now() - a
        if lam:
            a = now()
            tau_hat = tr.from_interior(tweedie(x, t, prior))
            b0 = now()
            raw = grad(tau_hat)
            c = now()
            g = tr.to_interior(raw)
            s = s + lam * tweedie_vjp(x, t, prior, g)
            e = now()
            t_prior += (b0 - a) + (e - c)
            t_grad += c - b0
        b = beta(t)
        x = x + (0.5 * b * x + b * s) * dt
        if i < STEPS - 1:
            x = x + np.sqrt(b * dt) * rng.standard_normal(x.shape)
    return tr.from_interior(x), t_prior, t_grad


def run(prior, sid, method):
    seed = scenes.index(sid)
    l = np.asarray(_logits[_index[sid]], np.float32)
    cam = Camera.from_metadata(meta[sid]["camera"])
    t0, c0 = now(), time.process_time()
    grad, n_cells = None, 0
    t1 = t2 = now()
    if method != "B1":
        hard = method.startswith("B3")
        if method[2] == "A":
            p, s = supported_map(l, cam, T, HI, hard=hard)
        else:
            p, s, _ = decoupled_map(l, cam, T, LO, HI, SHIFT, hard=hard)
        t1 = now()
        if s.any():
            centers, values = support_cells(p, s)
            grad, n_cells = (lambda tau: log_survival_grad(tau, centers, values)), len(centers)
        t2 = now()
    tau, t_prior, t_grad = timed_sample(prior, grad, 1.0 if grad else 0.0, seed)
    t3 = now()
    row = {"scene": sid, "method": method, "n_cells": n_cells, "projection": t1 - t0, "weights": t2 - t1, "gradient": t_grad, "prior": t_prior,
           "sampler_other": (t3 - t2) - t_grad - t_prior, "sampling": t3 - t2, "total": t3 - t0, "cpu": time.process_time() - c0}
    return tau, grad, row


def plan(budget):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "timings.csv"
    order = []
    for r in range(REPEATS):
        jobs = [(s, m) for s in pick_scenes() for m in METHODS]
        order += [(r, *jobs[k]) for k in np.random.default_rng(100 + r).permutation(len(jobs))]
    done = sum(1 for _ in open(f)) - 1 if f.exists() else 0
    prior = make_prior()
    t0 = now()
    for _ in range(2):
        run(prior, pick_scenes()[12], "M2D@0.05")             # warm-up, thrown away
    start = time.strftime("%H:%M:%S")
    longest = 0
    with open(f, "a", newline="") as fh:
        w = None
        for k, (r, s, m) in enumerate(order[done:]):
            if now() - t0 + longest > budget:
                break
            _, _, row = run(prior, s, m)
            row = {"repeat": r, "session": start, **row}
            if w is None:
                w = csv.DictWriter(fh, fieldnames=list(row))
                if done == 0:
                    w.writeheader()
            w.writerow(row)
            fh.flush()
            longest = max(longest, row["total"])
            done += 1
    print(f"{done} of {len(order)} timings")


def verify():
    prior = make_prior()
    for s in [pick_scenes()[k] for k in (2, 12, 20)]:
        for m in METHODS:
            tau, grad, row = run(prior, s, m)
            same = np.array_equal(tau, sample(prior, grad, 1.0 if grad else 0.0, n=N, n_steps=STEPS, seed=scenes.index(s)))
            print(s, m, "identical" if same else "DIFFERENT", f"{row['total']:.2f} s, {row['n_cells']} cells", flush=True)


def detector():
    import torch
    from PIL import Image
    from transformers import SegformerForSemanticSegmentation

    from perception.corruptions import corrupt
    from perception.dataset import MEAN, STD
    from perception.models.segformer import mirror_logit
    devices = ["cpu 1 thread", "cpu 4 threads"] + (["mps"] if torch.backends.mps.is_available() else [])
    rows, gaps = [], []
    for dev in devices:
        torch.set_num_threads(1 if dev == "cpu 1 thread" else 4)
        d = "mps" if dev == "mps" else "cpu"
        model = SegformerForSemanticSegmentation.from_pretrained("checkpoints/segformer_seed0/best").to(d).eval()
        ids = list(_index)
        with torch.no_grad():
            for r in range(-1, REPEATS):                         # repeat -1 is the warm-up
                for s in pick_scenes():
                    t0 = now()
                    img = np.array(Image.open(f"data/rgb/val/{s}.png"), dtype=np.float32) / 255
                    t1 = now()
                    img = corrupt(img, COND, seed=ids.index(s))  # makes the test noise; not part of the method
                    t2 = now()
                    x = torch.from_numpy(((img - MEAN) / STD).transpose(2, 0, 1).copy())[None].float()
                    out = mirror_logit(model, x.to(d)).cpu().numpy()[0]
                    t3 = now()
                    if r < 0:
                        gaps.append(float(np.abs(out - np.asarray(_logits[_index[s]], np.float32)).max()))
                    else:
                        rows.append({"device": dev, "repeat": r, "scene": s, "load": t1 - t0, "detector": t3 - t2})
    OUT.mkdir(parents=True, exist_ok=True)
    name = OUT / f"detector_{platform.system().lower()}.csv"
    with open(name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for dev in devices:
        v = [1000 * r["detector"] for r in rows if r["device"] == dev]
        print(dev, f"median {np.median(v):.1f} ms, quartiles {np.percentile(v, 25):.1f} to {np.percentile(v, 75):.1f}")
    print("largest difference from the saved logits", max(gaps))


def memory():
    rows = []
    for size, k in [("small", 2), ("middle", 12), ("large", 22)]:
        for m in METHODS:
            r = subprocess.run([sys.executable, "-m", "experiments.benchmark.run_benchmark", "memory-one", "--method", m, "--scene", pick_scenes()[k]],
                               capture_output=True, text=True, check=True)
            rows.append({"map": size, **json.loads(r.stdout.strip().splitlines()[-1])})
            print(rows[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "memory.json").write_text(json.dumps(rows, indent=1))


def memory_one(sid, method):
    unit = 1024**2 if sys.platform == "darwin" else 1024
    prior = make_prior()
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit
    _, _, row = run(prior, sid, method)
    print(json.dumps({"scene": sid, "method": method, "n_cells": row["n_cells"], "start_mb": before, "peak_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["plan", "verify", "detector", "memory", "memory-one"])
    p.add_argument("--budget", type=float, default=1e9)
    p.add_argument("--method")
    p.add_argument("--scene")
    a = p.parse_args()
    {"plan": lambda: plan(a.budget), "verify": verify, "detector": detector, "memory": memory, "memory-one": lambda: memory_one(a.scene, a.method)}[a.what]()

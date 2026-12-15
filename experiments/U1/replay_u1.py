# Replay of finished U1 runs for a few scenes (lambda = 1, same seeds), to see when the route is chosen.
#   python -m experiments.U1.replay_u1 --part 0      (parts 0 to 3)
# Same update as planning/integration/guided_planner.py; it only records the route probabilities on the way.
# Writes results/U1/explain/replay_<part>.csv
import argparse
import json

import numpy as np
import pandas as pd

from experiments.U1.u1_config import LOGITS, OUT, t_fit, val_rows
from geometry.projection.camera import Camera
from geometry.projection.floor_projection import decoupled_map, support_level, supported_map
from guidance.method_2_pixel_uncertainty.log_survival import log_survival_grad, support_cells
from trajectory_planner import guidance as seg
from trajectory_planner import trajectory as tr
from trajectory_planner.diffusion import T_MIN, beta
from trajectory_planner.prior import make_prior
from trajectory_planner.score import responsibilities, score, tweedie, tweedie_vjp

JOBS = [("noise_0.05", s) for s in ["val_010166", "val_010429", "val_010392", "val_010070", "val_010164", "val_010386",
                                    "val_010399", "val_010206"]]
JOBS += [("blur_2", s) for s in ["val_010426", "val_010222", "val_010462", "val_010470"]]
METHODS = ["B3A@0.5", "M2A@0.5", "B3D@0.05", "M2D@0.05"]
STEPS, N = 500, 16

parser = argparse.ArgumentParser()
parser.add_argument("--part", type=int, required=True)
part = parser.parse_args().part
T = t_fit()
LO, HI = support_level(T, 0.05), support_level(T, 0.5)
shifts = json.loads((OUT / "geometry" / "decoupled_offsets.json").read_text())["conditions"]
scenes = (OUT / "scenes.txt").read_text().split()
meta = {r["scene_id"]: r for r in val_rows()}
prior = make_prior()
dt = (1 - T_MIN) / STEPS
rows, checks = [], []
for cond, sid in JOBS[part::4]:
    ids = (LOGITS / cond / "val_ids.txt").read_text().split()
    l = np.asarray(np.load(LOGITS / cond / "val_logits.npy", mmap_mode="r")[ids.index(sid)], np.float32)
    cam = Camera.from_metadata(meta[sid]["camera"])
    a, b = np.array(meta[sid]["mirror"]["floor_segment"])
    for m in METHODS:
        hard = m.startswith("B3")
        p, s = supported_map(l, cam, T, HI, hard=hard) if m[2] == "A" else decoupled_map(l, cam, T, LO, HI, shifts[cond]["fallback_shift"], hard=hard)[:2]
        if not s.any():
            continue
        centers, values = support_cells(p, s)
        rng = np.random.default_rng(scenes.index(sid))
        x = rng.standard_normal((N, prior.means.shape[1]))
        for i in range(STEPS):
            t = 1.0 - i * dt
            if i % 10 == 0:
                q = responsibilities(x, t, prior).mean(0)
                rows.append({"condition": cond, "scene": sid, "method": m, "t": t, **{f"route{k}": q[k] for k in range(5)}})
            sc = score(x, t, prior)
            g = tr.to_interior(log_survival_grad(tr.from_interior(tweedie(x, t, prior)), centers, values))
            sc = sc + tweedie_vjp(x, t, prior, g)
            bt = beta(t)
            x = x + (0.5 * bt * x + bt * sc) * dt
            if i < STEPS - 1:
                x = x + np.sqrt(bt * dt) * rng.standard_normal(x.shape)
        tau = tr.from_interior(x)
        old = np.load(OUT / "runs" / cond / m.replace("@", "_pi") / "lam1_steps500" / "trajectories.npz")[f"{sid}/{m}"]
        checks.append({"condition": cond, "scene": sid, "method": m, "replayed": (seg.min_clearance(tau, a, b) < seg.ROBOT_RADIUS).mean(),
                       "logged": (seg.min_clearance(old.astype(float), a, b) < seg.ROBOT_RADIUS).mean(), "largest_gap_m": np.abs(tau - old).max()})
pd.DataFrame(rows).to_csv(OUT / "explain" / f"replay_{part}.csv", index=False)
pd.DataFrame(checks).to_csv(OUT / "explain" / f"replay_check_{part}.csv", index=False)
print(pd.DataFrame(checks).to_string())

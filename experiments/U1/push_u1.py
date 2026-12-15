# Sideways push of each cost map before the route is chosen (exploratory, after U1).
#   python -m experiments.U1.push_u1 --cond noise_0.05
# Every map is evaluated on the same states: the unguided chain (B1, same seeds) at t = 0.9, 0.8, 0.7, 0.6.
# The push is the x component of J^T g summed over waypoints (x is sideways: start and goal are both at x = 0).
# It is linear in the cells, so it splits exactly by where a cell is and by how confident the detector was.
# No trajectories are planned here. Writes results/U1/explain/push_<cond>.csv
import argparse
import json

import numpy as np
import pandas as pd

from experiments.U1.u1_config import LOGITS, OUT, stratum, t_fit, val_rows
from geometry.projection.camera import Camera
from geometry.projection.floor_projection import decoupled_map, support_level, supported_map
from guidance.method_2_pixel_uncertainty.log_survival import log_survival_grad, support_cells
from trajectory_planner import guidance as seg
from trajectory_planner import trajectory as tr
from trajectory_planner.diffusion import T_MIN, beta
from trajectory_planner.prior import make_prior, sample_prior
from trajectory_planner.score import score, tweedie, tweedie_vjp

parser = argparse.ArgumentParser()
parser.add_argument("--cond", required=True)
args = parser.parse_args()
cond = args.cond

NEAR = 0.30            # a cell counts as near the mirror if it is within 0.30 m of the true segment
STEPS, N = 500, 16
AT = [50, 100, 150, 200]
T = t_fit()
LO, HI = support_level(T, 0.05), support_level(T, 0.5)
shift = json.loads((OUT / "geometry" / "decoupled_offsets.json").read_text())["conditions"][cond]["fallback_shift"]
scenes = (OUT / "scenes.txt").read_text().split()
meta = {r["scene_id"]: r for r in val_rows()}
b1 = pd.read_csv(OUT / "runs/none/B1/lam0_steps500/per_scene.csv").set_index("scene")
index = {s: i for i, s in enumerate((LOGITS / cond / "val_ids.txt").read_text().split())}
L = np.load(LOGITS / cond / "val_logits.npy", mmap_mode="r")
prior = make_prior()
paths = tr.from_interior(sample_prior(prior, 2000, np.random.default_rng(7))[0])
dt = (1 - T_MIN) / STEPS


def to_segment(p, s):
    a, b = np.array(s)
    t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * (b - a)), axis=1)


def cell_map(l, cam, name, hard):
    if name == "0.5":
        p, s = supported_map(l, cam, T, HI, hard=hard)
    else:
        p, s, _ = decoupled_map(l, cam, T, LO, HI, shift, hard=hard)
    return support_cells(p, s) + (p[s],)


def push(states, centers, values):
    if len(centers) == 0:
        return 0.0
    out = []
    for t, x in states:
        g = tr.to_interior(log_survival_grad(tr.from_interior(tweedie(x, t, prior)), centers, values))
        out.append(tweedie_vjp(x, t, prior, g).reshape(N, -1, 2)[:, :, 0].sum(1).mean())
    return float(np.mean(out))


rows = []
for k, sid in enumerate(scenes):
    r = meta[sid]
    if not r["has_mirror"] or bool(b1.goal_blocked[sid]):
        continue
    segment = np.array(r["mirror"]["floor_segment"])
    hit = seg.min_clearance(paths, *segment) < seg.ROBOT_RADIUS
    left = paths[:, tr.H // 2, 0] < 0
    rng = np.random.default_rng(k)
    x, states = rng.standard_normal((N, prior.means.shape[1])), []
    for i in range(max(AT) + 1):
        t = 1 - i * dt
        if i in AT:
            states.append((t, x.copy()))
        b = beta(t)
        x = x + (0.5 * b * x + b * score(x, t, prior)) * dt + np.sqrt(b * dt) * rng.standard_normal(x.shape)
    row = {"condition": cond, "scene": sid, "stratum": stratum(r),
           "hit_left": hit[left].mean(), "hit_right": hit[~left].mean()}
    cam = Camera.from_metadata(r["camera"])
    l = np.asarray(L[index[sid]], np.float32)
    for name, tag in [("0.5", "A"), ("0.05D", "D")]:
        c, vb, _ = cell_map(l, cam, name, True)
        _, vm, p = cell_map(l, cam, name, False)
        near = to_segment(c, segment) <= NEAR if len(c) else np.zeros(0, bool)
        groups = {"near": near, "far": ~near, "p_lt_0.5": p < 0.5, "p_0.5_0.9": (p >= 0.5) & (p < 0.9), "p_ge_0.9": p >= 0.9}
        for g, keep in groups.items():
            row[f"B3{tag}_{g}"] = push(states, c[keep], vb[keep])
            row[f"M2{tag}_{g}"] = push(states, c[keep], vm[keep])
            row[f"cells{tag}_{g}"] = int(keep.sum())
    rows.append(row)
out = OUT / "explain"
out.mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(out / f"push_{cond}.csv", index=False)
print(cond, len(rows), "scenes")

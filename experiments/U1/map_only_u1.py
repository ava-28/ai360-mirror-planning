# What the cost maps say without the diffusion sampler (exploratory).
#   python -m experiments.U1.map_only_u1 --cond noise_0.05
# 160 fixed paths from the prior get weights exp(-cost) (lambda = 1) and we ask how much weight lands on paths that
# really hit the mirror. Same paths for every scene and method. Writes results/U1/explain/map_only_<cond>.csv
import argparse
import json

import numpy as np
import pandas as pd

from experiments.U1.u1_config import LOGITS, OUT, stratum, t_fit, val_rows
from geometry.projection.camera import Camera
from geometry.projection.floor_projection import decoupled_map, support_level, supported_map
from guidance.method_2_pixel_uncertainty.log_survival import log_survival, support_cells
from trajectory_planner import guidance as seg
from trajectory_planner import trajectory as tr
from trajectory_planner.prior import make_prior, sample_prior

parser = argparse.ArgumentParser()
parser.add_argument("--cond", required=True)
cond = parser.parse_args().cond
T = t_fit()
LO, HI = support_level(T, 0.05), support_level(T, 0.5)
shift = json.loads((OUT / "geometry" / "decoupled_offsets.json").read_text())["conditions"][cond]["fallback_shift"]
meta = {r["scene_id"]: r for r in val_rows()}
b1 = pd.read_csv(OUT / "runs/none/B1/lam0_steps500/per_scene.csv").set_index("scene")
index = {s: i for i, s in enumerate((LOGITS / cond / "val_ids.txt").read_text().split())}
L = np.load(LOGITS / cond / "val_logits.npy", mmap_mode="r")
paths = tr.from_interior(sample_prior(make_prior(), 160, np.random.default_rng(5))[0])


def cost(centers, values):
    if len(centers) == 0:
        return np.zeros(len(paths))
    return -np.concatenate([log_survival(paths[k:k + 40], centers, values) for k in range(0, len(paths), 40)])


rows = []
for sid in (OUT / "scenes.txt").read_text().split():
    r = meta[sid]
    if not r["has_mirror"] or bool(b1.goal_blocked[sid]):
        continue
    hit = seg.min_clearance(paths, *np.array(r["mirror"]["floor_segment"])) < seg.ROBOT_RADIUS
    l, cam = np.asarray(L[index[sid]], np.float32), Camera.from_metadata(r["camera"])
    row = {"condition": cond, "scene": sid, "stratum": stratum(r), "prior": hit.mean()}
    for tag in "AD":
        for m, hard in [("B3", True), ("M2", False)]:
            p, s = supported_map(l, cam, T, HI, hard=hard) if tag == "A" else decoupled_map(l, cam, T, LO, HI, shift, hard=hard)[:2]
            c = cost(*support_cells(p, s))
            w = np.exp(-(c - c.min()))
            row[m + tag] = (w * hit).sum() / w.sum()
    rows.append(row)
pd.DataFrame(rows).to_csv(OUT / "explain" / f"map_only_{cond}.csv", index=False)
print(cond, len(rows))

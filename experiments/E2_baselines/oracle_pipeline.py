# Oracle pipeline on test scenes (proposal checkpoint for the first report: B0, B2, plus B1).
#   B1  no perception: unguided prior samples
#   B0  oracle obstacle: exact mirror segment, smooth collision cost (trajectory_planner.guidance)
#   B2  ground-truth mask -> floor projection -> occupancy map -> log-survival guidance
# All methods use the same scenes and the same sampler seeds, so results are paired.
#
#   python -m experiments.E2_baselines.oracle_pipeline --n-scenes 200
#
# Needs only numpy / pillow / matplotlib.

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from geometry.projection.camera import Camera
from geometry.projection.floor_projection import GRID_MIN, CELL, N_CELLS, occupancy_map, true_footprint
from guidance.method_2_pixel_uncertainty.log_survival import log_survival_grad, occupied_cells
from planning.integration.guided_planner import sample
from trajectory_planner import guidance as seg_cost
from trajectory_planner import trajectory as tr
from trajectory_planner.prior import make_prior

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data")
parser.add_argument("--split", default="test")
parser.add_argument("--n-scenes", type=int, default=200)
parser.add_argument("--samples", type=int, default=16)
parser.add_argument("--steps", type=int, default=500)
parser.add_argument("--lam", type=float, default=1.0)
parser.add_argument("--out", default="results/E2_oracle")
args = parser.parse_args()

out = Path(args.out)
(out / "figures").mkdir(parents=True, exist_ok=True)
prior = make_prior()
data = Path(args.data)

# first n test scenes that contain a mirror, in id order
scenes = []
with open(data / "metadata" / f"{args.split}.jsonl") as f:
    for line in f:
        r = json.loads(line)
        if r["has_mirror"]:
            scenes.append(r)
scenes = scenes[:args.n_scenes]
print(f"{len(scenes)} scenes, {args.samples} samples each, {args.steps} steps, lambda = {args.lam}")

rows = []
examples = []
t_start = time.time()
for i, r in enumerate(scenes):
    sid = r["scene_id"]
    m = r["mirror"]
    a, b = np.array(m["floor_segment"])
    cam = Camera.from_metadata(r["camera"])
    mask = (np.array(Image.open(data / "masks" / args.split / f"{sid}.png")) > 127).astype(float)

    # B2 map, and how well it matches the true footprint
    occ = occupancy_map(mask, cam)
    true = true_footprint(m["floor_segment"])
    hit = occ > 0.5
    coverage = (hit & true).sum() / max(true.sum(), 1)
    extra_area = (hit & ~true).sum() * CELL**2
    centers, log1mp = occupied_cells(occ)

    # is the goal itself inside the mirror footprint? then no path can be safe
    gx, gy = ((tr.GOAL - GRID_MIN) / CELL).astype(int)
    goal_blocked = bool(true[gy, gx])

    methods = {
        "B1": (None, 0.0),
        "B0": (lambda tau: -seg_cost.collision_cost_grad(tau, a, b), args.lam),
        "B2": (lambda tau: log_survival_grad(tau, centers, log1mp), args.lam),
    }
    paths = {}
    for name, (grad, lam) in methods.items():
        tau = sample(prior, grad, lam, n=args.samples, n_steps=args.steps, seed=i)
        clearance = seg_cost.min_clearance(tau, a, b)
        rows.append({"scene": sid, "method": name, "bottom_z": m["bottom_z"], "goal_blocked": goal_blocked,
                     "collision_rate": float((clearance < seg_cost.ROBOT_RADIUS).mean()),
                     "path_length": float(tr.path_length(tau).mean()),
                     "min_clearance": float(np.median(clearance)),
                     "map_coverage": float(coverage), "map_extra_m2": float(extra_area)})
        paths[name] = tau
    if len(examples) < 6 and not goal_blocked:
        examples.append((sid, m, occ, paths))
    if (i + 1) % 20 == 0:
        print(f"  {i + 1}/{len(scenes)} scenes  ({time.time() - t_start:.0f}s)")

with open(out / "per_scene.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)


def summarize(sel):
    return {"scenes": len(sel),
            "collision_rate": float(np.mean([x["collision_rate"] for x in sel])),
            "scenes_with_any_collision": float(np.mean([x["collision_rate"] > 0 for x in sel])),
            "path_length": float(np.mean([x["path_length"] for x in sel])),
            "median_clearance": float(np.median([x["min_clearance"] for x in sel]))}


def bootstrap(values, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


summary = {"config": vars(args), "goal_blocked_scenes": sum(x["goal_blocked"] for x in rows) // 3}
for name in ["B1", "B0", "B2"]:
    mine = [x for x in rows if x["method"] == name and not x["goal_blocked"]]
    s = {"all": summarize(mine),
         "floor_contact": summarize([x for x in mine if x["bottom_z"] == 0]),
         "raised": summarize([x for x in mine if x["bottom_z"] > 0])}
    s["all"]["collision_rate_95ci"] = bootstrap([x["collision_rate"] for x in mine])
    summary[name] = s
b2 = [x for x in rows if x["method"] == "B2"]
summary["B2_map"] = {
    "coverage_floor_contact": float(np.mean([x["map_coverage"] for x in b2 if x["bottom_z"] == 0])),
    "coverage_raised": float(np.mean([x["map_coverage"] for x in b2 if x["bottom_z"] > 0])),
    "extra_area_m2_floor_contact": float(np.mean([x["map_extra_m2"] for x in b2 if x["bottom_z"] == 0])),
    "extra_area_m2_raised": float(np.mean([x["map_extra_m2"] for x in b2 if x["bottom_z"] > 0])),
}
summary["seconds"] = time.time() - t_start
(out / "summary.json").write_text(json.dumps(summary, indent=2))

lines = ["# Oracle pipeline (first report)", "",
         f"{len(scenes)} {args.split} scenes with a mirror, {args.samples} samples per scene, "
         f"{args.steps} Euler-Maruyama steps, lambda = {args.lam}. "
         f"{summary['goal_blocked_scenes']} scenes where the goal lies inside the mirror footprint are excluded.", "",
         "| method | subset | scenes | collision rate | scenes with any collision | mean path length (m) | median clearance (m) |",
         "|---|---|---|---|---|---|---|"]
for name in ["B1", "B0", "B2"]:
    for subset in ["all", "floor_contact", "raised"]:
        s = summary[name][subset]
        ci = s.get("collision_rate_95ci")
        rate = f"{s['collision_rate']:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")
        lines.append(f"| {name} | {subset} | {s['scenes']} | {rate} | {s['scenes_with_any_collision']:.3f} | "
                     f"{s['path_length']:.3f} | {s['median_clearance']:.3f} |")
mp = summary["B2_map"]
lines += ["", "B2 occupancy map vs true footprint (cells with p > 0.5):", "",
          "| subset | footprint covered | extra area (m^2) |", "|---|---|---|",
          f"| floor contact | {mp['coverage_floor_contact']:.3f} | {mp['extra_area_m2_floor_contact']:.3f} |",
          f"| raised | {mp['coverage_raised']:.3f} | {mp['extra_area_m2_raised']:.3f} |"]
(out / "table.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# example scenes, top-down
fig, axes = plt.subplots(len(examples), 3, figsize=(13, 4.3 * len(examples)), squeeze=False)
extent = [GRID_MIN, GRID_MIN + N_CELLS * CELL] * 2
for row, (sid, m, occ, paths) in zip(axes, examples):
    a, b = np.array(m["floor_segment"])
    for ax, name in zip(row, ["B1", "B0", "B2"]):
        ax.imshow(occ, origin="lower", extent=extent, cmap="Greys", vmin=0, vmax=1, alpha=0.5)
        tau = paths[name]
        bad = seg_cost.min_clearance(tau, a, b) < seg_cost.ROBOT_RADIUS
        ax.plot(tau[~bad, :, 0].T, tau[~bad, :, 1].T, color="C0", lw=0.8, alpha=0.6)
        ax.plot(tau[bad, :, 0].T, tau[bad, :, 1].T, color="C3", lw=0.8, alpha=0.8)
        ax.plot([a[0], b[0]], [a[1], b[1]], "k", lw=3)
        ax.plot(*tr.START, "go")
        ax.plot(*tr.GOAL, "r*", ms=10)
        ax.set_xlim(-2.5, 2.5)
        ax.set_ylim(-2, 3.2)
        ax.set_aspect("equal")
        ax.set_title(f"{sid} {name}  bottom_z={m['bottom_z']:.2f}  ({bad.sum()}/{len(tau)} collide)", fontsize=9)
fig.suptitle("grey = B2 occupancy map from the GT mask, black = true mirror, red = colliding samples")
fig.tight_layout()
fig.savefig(out / "figures" / "examples.png", dpi=110)
print(f"\nsaved to {out}  ({summary['seconds']:.0f}s)")

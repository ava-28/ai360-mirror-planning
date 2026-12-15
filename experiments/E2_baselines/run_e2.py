# Planning comparison on test scenes (proposal, "Baselines and Evaluation").
#   B1    no perception (prior samples)
#   B0    oracle obstacle: exact mirror segment, smooth collision cost
#   B2    ground-truth mask -> projection -> log-survival
#   B3    detector mask thresholded at 0.5 -> projection -> hard cost (p = 1 - 1e-3 on the map)
#   M1    calibrated detector probabilities -> projection -> linear soft cost  sum_c w_c p_c
#   M2    calibrated detector probabilities -> projection -> log-survival   sum_c w_c log(1 - p_c)
#   M2zs  same as M2 with the zero-shot ADE20K detector
# Corrected projection (temperature-independent support, see geometry/projection/floor_projection.py);
# all three share exactly the same support and cells, only the per-cell values differ:
#   B3A   hard values P_MAX on the support          (= B3 when --support-pi 0.5)
#   M1A   linear soft cost with p = sigmoid(max logit / T) on the support
#   M2A   log-survival surrogate with the same p on the support
#   Append @pi to a corrected-projection method to set its support threshold, e.g. M2A@0.05.
# Decoupled support (U1): B3D, M1D, M2D take their columns from the @pi level but their contact rows from
# the 0.5 level (decoupled_map in floor_projection.py); --decoupled-shift is the fallback row offset.
# Every method sees the same scenes and the same sampler seed per scene (paired comparison).
#
#   python -m experiments.E2_baselines.run_e2 --methods B1 B0 B2 B3 M1 M2 M2zs --out results/E2_main
#
# Mirror scenes report collisions against the true mirror; mirror-free scenes report path
# length and how often samples take a wide (+-1.2 m) detour that nothing required.
# Outputs: per_scene.csv (scene means, same format as before), per_trajectory.csv (one row per
# trajectory), summary.json, table.md, and trajectories.npz with --save-trajectories.
# The script refuses to write into a folder that already has results.

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from geometry.projection.camera import Camera
from geometry.projection.floor_projection import (CELL, GRID_MIN, P_MAX, decoupled_map, occupancy_map,
                                                  support_level, supported_map, true_footprint)
from guidance.method_2_pixel_uncertainty.log_survival import log_survival_grad, occupied_cells, support_cells
from planning.integration.guided_planner import sample
from trajectory_planner import guidance as seg_cost
from trajectory_planner import trajectory as tr
from trajectory_planner.prior import make_prior
from trajectory_planner.score import responsibilities

parser = argparse.ArgumentParser()
parser.add_argument("--methods", nargs="+", default=["B1", "B0", "B2", "B3", "M1", "M2", "M2zs"])
parser.add_argument("--data", default="data")
parser.add_argument("--split", default="test")
parser.add_argument("--n-scenes", type=int, default=200, help="first n scenes of the split (with and without mirrors)")
parser.add_argument("--samples", type=int, default=16)
parser.add_argument("--steps", type=int, default=200)
parser.add_argument("--lam", type=float, default=1.0)
parser.add_argument("--detector", default="outputs/seed0")
parser.add_argument("--zero-shot", default="outputs/zero_shot")
parser.add_argument("--e1-metrics", default="results/E1/e1_metrics.json", help="for the fitted temperatures")
parser.add_argument("--temp-scale", type=float, default=1.0, help="E4: use T = scale * T_fitted")
parser.add_argument("--support-pi", type=float, default=None,
                    help="support threshold for B3A/M1A/M2A; default: the value chosen on validation "
                         "in results/projection/support_selection_<detector>.json")
parser.add_argument("--save-trajectories", action="store_true")
parser.add_argument("--scenes-file", default=None,
                    help="text file with scene ids; replaces --n-scenes; scene k in the file uses seed k")
parser.add_argument("--det-temperature", type=float, default=None,
                    help="temperature for the detector logits (default: fitted value for that folder in --e1-metrics)")
parser.add_argument("--decoupled-shift", type=float, default=None,
                    help="fallback row offset for decoupled methods (results/U1/geometry/decoupled_offsets.json)")
parser.add_argument("--out", required=True)
args = parser.parse_args()

out = Path(args.out)
if (out / "per_scene.csv").exists() or (out / "summary.json").exists():
    raise SystemExit(f"{out} already has results; choose a new --out (existing results are never overwritten)")
out.mkdir(parents=True, exist_ok=True)
data = Path(args.data)
prior = make_prior()
wide_modes = [i for i, o in enumerate(tr.OFFSETS) if abs(o) > 1.0]

temps = json.loads(Path(args.e1_metrics).read_text())


class Logits:
    def __init__(self, folder):
        folder = Path(folder)
        ids = (folder / f"{args.split}_ids.txt").read_text().split()
        self.index = {sid: i for i, sid in enumerate(ids)}
        self.logits = np.load(folder / f"{args.split}_logits.npy", mmap_mode="r")
        T = args.det_temperature if args.det_temperature is not None else temps[folder.name]["temperature"]
        self.T = T * args.temp_scale

    def raw(self, sid):
        return np.asarray(self.logits[self.index[sid]], dtype=np.float32)

    def probs(self, sid):
        return 1 / (1 + np.exp(-self.raw(sid) / self.T))


def base(method):
    return method.split("@")[0]


need_det = any(base(m) in ["B3", "M1", "M2", "B3A", "M1A", "M2A", "B3D", "M1D", "M2D"] for m in args.methods)
det = Logits(args.detector) if need_det else None
zs = Logits(args.zero_shot) if "M2zs" in args.methods else None

with open(data / "metadata" / f"{args.split}.jsonl") as f:
    scenes = [json.loads(line) for line in f]
if args.scenes_file:
    by_id = {r["scene_id"]: r for r in scenes}
    scenes = [by_id[s] for s in Path(args.scenes_file).read_text().split()]
else:
    scenes = scenes[:args.n_scenes]
print(f"{len(scenes)} scenes ({sum(r['has_mirror'] for r in scenes)} with a mirror), methods {args.methods}, "
      f"{args.samples} samples, {args.steps} steps, lambda {args.lam}, temperature scale {args.temp_scale}")
if det:
    print(f"detector {args.detector}: T = {det.T:.3f}")
if zs:
    print(f"zero-shot: T = {zs.T:.3f}")
levels = {}
if any(base(m).endswith("D") for m in args.methods) and args.decoupled_shift is None:
    raise SystemExit("decoupled methods need --decoupled-shift")
if any(base(m)[-1] in "AD" for m in args.methods):
    if args.support_pi is None and any(base(m).endswith("A") and "@" not in m for m in args.methods):
        chosen = Path("results/projection") / f"support_selection_{Path(args.detector).name}.json"
        args.support_pi = json.loads(chosen.read_text())["chosen_pi_s"]
    for m in args.methods:
        if base(m)[-1] in "AD":
            pi_s = float(m.split("@")[1]) if "@" in m else args.support_pi
            # the level is fixed at the fitted temperature, so it does not move with --temp-scale
            levels[m] = (pi_s, support_level(det.T / args.temp_scale, pi_s))
            print(f"{m}: support pi_s = {pi_s} -> logit level {levels[m][1]:.3f}")


def cell_guidance(p, values_from_p):
    centers, log1mp = occupied_cells(p)
    values = values_from_p(p, centers, log1mp)
    return lambda tau: log_survival_grad(tau, centers, values)


def support_guidance(p, support, linear=False):
    centers, log1mp = support_cells(p, support)
    values = -p[support] if linear else log1mp
    return lambda tau: log_survival_grad(tau, centers, values)


def trajectory_stats(tau):
    # per trajectory: length, roughness (mean |second difference|), largest lateral offset
    second = np.linalg.norm(tau[:, 2:] - 2 * tau[:, 1:-1] + tau[:, :-2], axis=-1).mean(1)
    line = tr.template(0.0)
    lateral = np.abs((tau - line) @ tr.lateral_direction()).max(1)
    return tr.path_length(tau), second, lateral


def log1mp_values(p, centers, log1mp):
    return log1mp


def linear_values(p, centers, log1mp):
    return -(1 - np.exp(log1mp))           # v_c = -p_c, so the sum is -(soft cost)


rows = []
col_file = open(out / "columns.csv", "w", newline="")
col_writer = csv.DictWriter(col_file, fieldnames=["scene", "method", "n_columns", "n_low_only", "rule", "mean_p",
                                                  "n_cells"])
col_writer.writeheader()
traj_file = open(out / "per_trajectory.csv", "w", newline="")
traj_fields = ["scene", "method", "traj", "seed", "lam", "temp_scale", "steps", "support_pi", "has_mirror",
               "goal_blocked", "bottom_z", "collided", "clearance", "success", "path_length", "roughness",
               "max_lateral_offset", "mode", "wide_detour", "batch_seconds", "seconds_per_trajectory"]
traj_writer = csv.DictWriter(traj_file, fieldnames=traj_fields)
traj_writer.writeheader()
saved = {}
t0 = time.time()
for i, r in enumerate(scenes):
    sid = r["scene_id"]
    cam = Camera.from_metadata(r["camera"])
    m = r["mirror"]
    goal_blocked = False
    if m is not None:
        a, b = np.array(m["floor_segment"])
        gx, gy = ((tr.GOAL - GRID_MIN) / CELL).astype(int)
        goal_blocked = bool(true_footprint(m["floor_segment"])[gy, gx])

    for method in args.methods:
        grad = None
        if method == "B0" and m is not None:
            grad = lambda tau: -seg_cost.collision_cost_grad(tau, a, b)
        elif method == "B2":
            mask = np.array(Image.open(data / "masks" / args.split / f"{sid}.png")) > 127
            grad = cell_guidance(occupancy_map(mask.astype(float), cam), log1mp_values)
        elif method == "B3":
            hard = (det.probs(sid) > 0.5).astype(float)
            occ = np.where(occupancy_map(hard, cam) > 0.5, P_MAX, 0.0)
            grad = cell_guidance(occ, log1mp_values)
        elif method == "M1":
            grad = cell_guidance(occupancy_map(det.probs(sid), cam), linear_values)
        elif method == "M2":
            grad = cell_guidance(occupancy_map(det.probs(sid), cam), log1mp_values)
        elif method == "M2zs":
            grad = cell_guidance(occupancy_map(zs.probs(sid), cam), log1mp_values)
        elif base(method) in ("B3A", "M1A", "M2A", "B3D", "M1D", "M2D"):
            hard = base(method).startswith("B3")
            if base(method).endswith("A"):
                p, support = supported_map(det.raw(sid), cam, det.T, levels[method][1], hard=hard)
                info = {}
            else:
                p, support, info = decoupled_map(det.raw(sid), cam, det.T, levels[method][1],
                                                 support_level(det.T / args.temp_scale, 0.5), args.decoupled_shift,
                                                 hard=hard)
            if support.any():
                grad = support_guidance(p, support, linear=base(method).startswith("M1"))
            col_writer.writerow({"scene": sid, "method": method, "n_columns": info.get("n_both", ""),
                                 "n_low_only": info.get("n_low_only", ""), "rule": info.get("rule", ""),
                                 "mean_p": float(p[support].mean()) if support.any() else "",
                                 "n_cells": int(support.sum())})

        ts = time.time()
        tau = sample(prior, grad, args.lam if grad else 0.0, n=args.samples, n_steps=args.steps, seed=i)
        batch_seconds = time.time() - ts
        modes = responsibilities(tr.to_interior(tau), 1e-6, prior).argmax(1)
        lengths, rough, lateral = trajectory_stats(tau)
        clearance = seg_cost.min_clearance(tau, a, b) if m is not None else np.full(len(tau), np.nan)
        collided = clearance < seg_cost.ROBOT_RADIUS
        row = {"scene": sid, "method": method, "has_mirror": r["has_mirror"], "goal_blocked": goal_blocked,
               "bottom_z": m["bottom_z"] if m else "", "path_length": float(lengths.mean()),
               "wide_detour_rate": float(np.isin(modes, wide_modes).mean()), "seconds": batch_seconds}
        if m is not None:
            row["collision_rate"] = float(collided.mean())
            row["median_clearance"] = float(np.median(clearance))
        rows.append(row)
        for k in range(len(tau)):
            traj_writer.writerow({
                "scene": sid, "method": method, "traj": k, "seed": i, "lam": args.lam if grad else 0.0,
                "temp_scale": args.temp_scale, "steps": args.steps,
                "support_pi": levels[method][0] if method in levels else "",
                "has_mirror": r["has_mirror"], "goal_blocked": goal_blocked, "bottom_z": m["bottom_z"] if m else "",
                "collided": int(collided[k]) if m is not None else "",
                "clearance": float(clearance[k]) if m is not None else "",
                "success": int(not collided[k]) if m is not None else 1,   # the goal is always reached by construction
                "path_length": float(lengths[k]), "roughness": float(rough[k]),
                "max_lateral_offset": float(lateral[k]), "mode": int(modes[k]),
                "wide_detour": int(modes[k] in wide_modes),
                "batch_seconds": batch_seconds, "seconds_per_trajectory": batch_seconds / len(tau)})
        if args.save_trajectories:
            saved[f"{sid}/{method}"] = tau.astype(np.float32)
    if (i + 1) % 20 == 0:
        print(f"  {i + 1}/{len(scenes)} scenes  ({time.time() - t0:.0f}s)", flush=True)

traj_file.close()
col_file.close()
if args.save_trajectories:
    np.savez_compressed(out / "trajectories.npz", **saved)

fields = ["scene", "method", "has_mirror", "goal_blocked", "bottom_z", "collision_rate", "median_clearance",
          "path_length", "wide_detour_rate", "seconds"]
with open(out / "per_scene.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)


def bootstrap(values, n=2000, seed=0):
    values = np.asarray(values)
    if len(values) == 0:
        return [float("nan")] * 2
    rng = np.random.default_rng(seed)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def mean(xs):
    return float(np.mean(xs)) if len(xs) else float("nan")


summary = {"config": vars(args), "seconds": time.time() - t0}
for method in args.methods:
    mine = [x for x in rows if x["method"] == method]
    mir = [x for x in mine if x["has_mirror"] and not x["goal_blocked"]]
    free = [x for x in mine if not x["has_mirror"]]
    summary[method] = {
        "mirror_scenes": len(mir),
        "collision_rate": mean([x["collision_rate"] for x in mir]),
        "collision_rate_95ci": bootstrap([x["collision_rate"] for x in mir]),
        "collision_rate_floor_contact": mean([x["collision_rate"] for x in mir if x["bottom_z"] == 0]),
        "collision_rate_raised": mean([x["collision_rate"] for x in mir if x["bottom_z"] != 0]),
        "path_length_mirror": mean([x["path_length"] for x in mir]),
        "free_scenes": len(free),
        "path_length_free": mean([x["path_length"] for x in free]),
        "wide_detour_rate_free": mean([x["wide_detour_rate"] for x in free]),
        "sampling_seconds_per_scene": mean([x["seconds"] for x in mine]),
    }
(out / "summary.json").write_text(json.dumps(summary, indent=2))

lines = [f"# {out.name}", "",
         f"{len(scenes)} {args.split} scenes, {args.samples} samples each, {args.steps} steps, lambda = {args.lam}, "
         f"temperature scale = {args.temp_scale}. Scenes whose goal lies inside the mirror footprint are left out "
         "of the collision numbers.", "",
         "| method | collision rate [95% CI] | floor contact | raised | path (mirror scenes) | path (no mirror) | wide detours (no mirror) | s / scene |",
         "|---|---|---|---|---|---|---|---|"]
for method in args.methods:
    s = summary[method]
    ci = s["collision_rate_95ci"]
    lines.append(f"| {method} | {s['collision_rate']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {s['collision_rate_floor_contact']:.3f} | "
                 f"{s['collision_rate_raised']:.3f} | {s['path_length_mirror']:.3f} | {s['path_length_free']:.3f} | "
                 f"{s['wide_detour_rate_free']:.3f} | {s['sampling_seconds_per_scene']:.1f} |")
(out / "table.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"\nsaved to {out} ({summary['seconds'] / 60:.1f} min)")

# Per-scene planning for the (future) confirmatory experiment and the Phase 3 compute benchmark.
#
# This re-implements, without change, the per-scene loop of the frozen experiments/E2_baselines/run_e2.py for the
# methods used in the confirmatory design (B1, B3A@pi, M2A@pi, B3D@pi, M2D@pi). run_e2.py cannot be imported (it
# parses arguments at module level) and is frozen, so it is not modified. Equivalence is checked by
# experiments/confirm/test_core.py, which requires trajectories identical to the stored held-out runs.
#
# Differences from run_e2.py that do not affect the numbers:
#   * one call plans one scene for several methods (so scenes, not runs, can be spread over workers);
#   * the sampler seed is passed explicitly (= global position of the scene in the frozen scene list, as in
#     run_e2.py with --scenes-file), so the result does not depend on the worker count or the order of execution.
import numpy as np

from geometry.projection.camera import Camera
from geometry.projection.floor_projection import CELL, GRID_MIN, decoupled_map, support_level, supported_map, true_footprint
from guidance.method_2_pixel_uncertainty.log_survival import log_survival_grad, support_cells
from planning.integration.guided_planner import sample
from trajectory_planner import guidance as seg_cost
from trajectory_planner import trajectory as tr
from trajectory_planner.prior import make_prior
from trajectory_planner.score import responsibilities

SUPPORTED = ("B1", "B3A", "M2A", "B3D", "M2D")
_PRIOR = None
_WIDE = [i for i, o in enumerate(tr.OFFSETS) if abs(o) > 1.0]


def prior():
    global _PRIOR
    if _PRIOR is None:
        _PRIOR = make_prior()
    return _PRIOR


def base(method):
    return method.split("@")[0]


def goal_blocked(meta):
    m = meta["mirror"]
    if m is None:
        return False
    gx, gy = ((tr.GOAL - GRID_MIN) / CELL).astype(int)
    return bool(true_footprint(m["floor_segment"])[gy, gx])


def guidance_for(method, raw_logits, cam, T, decoupled_shift):
    """Gradient function of the log-safety term for one method, or None (no detected support / B1)."""
    b = base(method)
    if b == "B1":
        return None, {}
    if b not in SUPPORTED:
        raise ValueError(f"method {method} not supported here")
    pi_s = float(method.split("@")[1])
    level = support_level(T, pi_s)               # temperature scale 1, as in the frozen configuration
    hard = b.startswith("B3")
    if b.endswith("A"):
        p, support = supported_map(raw_logits, cam, T, level, hard=hard)
        info = {}
    else:
        p, support, info = decoupled_map(raw_logits, cam, T, level, support_level(T, 0.5), decoupled_shift, hard=hard)
    info = dict(info, n_cells=int(support.sum()))
    if not support.any():
        return None, info
    centers, log1mp = support_cells(p, support)
    return (lambda tau: log_survival_grad(tau, centers, log1mp)), info


def plan_scene(meta, raw_logits, seed, methods, lam, T, decoupled_shift, steps=500, samples=16):
    """Plan one scene for every method. raw_logits: float32 (256, 256), as read from the float16 logit store.
    Returns {method: dict(tau, collided, clearance, path_length, mode, wide, lam_used, info)} and goal_blocked."""
    cam = Camera.from_metadata(meta["camera"])
    m = meta["mirror"]
    out = {}
    for method in methods:
        grad, info = guidance_for(method, raw_logits, cam, T, decoupled_shift)
        lam_used = lam if grad else 0.0
        tau = sample(prior(), grad, lam_used, n=samples, n_steps=steps, seed=seed)
        modes = responsibilities(tr.to_interior(tau), 1e-6, prior()).argmax(1)
        lengths = tr.path_length(tau)
        if m is not None:
            a, b = np.array(m["floor_segment"])
            clearance = seg_cost.min_clearance(tau, a, b)
            collided = clearance < seg_cost.ROBOT_RADIUS
        else:
            clearance = np.full(len(tau), np.nan)
            collided = np.zeros(len(tau), dtype=bool)
        out[method] = {"tau": tau.astype(np.float32), "collided": collided, "clearance": clearance,
                       "path_length": lengths, "mode": modes, "wide": np.isin(modes, _WIDE), "lam_used": lam_used,
                       "info": info}
    return out, goal_blocked(meta)

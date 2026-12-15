"""Trajectories, fixed endpoints, and smooth path templates.

A trajectory is tau in R^{H x 2}: H waypoints (x, y) on the floor.
tau[0] = START and tau[-1] = GOAL are fixed. Only the H - 2 interior
waypoints are random, so the diffusion runs on the flattened interior

    z = tau[1:-1].reshape(-1)  in R^D,  D = 2 (H - 2),

ordered as [x_1, y_1, x_2, y_2, ...].
"""
import numpy as np

# Default problem, in world coordinates of dataset_v1 (metres).
# The camera sits at y = -2.2 looking along +y; mirrors have centre y in [0.3, 2.6].
START = np.array([0.0, -1.5])
GOAL = np.array([0.0, 2.5])
H = 64
OFFSETS = np.array([-1.2, -0.6, 0.0, 0.6, 1.2])  # lateral detour sizes (m)


def path_parameter(H=H):
    """s_h = h / (H - 1), h = 0..H-1. Shape (H,)."""
    return np.linspace(0.0, 1.0, H)


def lateral_direction(start=START, goal=GOAL):
    """Unit vector perpendicular to goal - start (rotated +90 degrees). Shape (2,)."""
    d = goal - start
    d = d / np.linalg.norm(d)
    return np.array([-d[1], d[0]])


def template(offset, start=START, goal=GOAL, H=H):
    """Straight line plus a lateral bump of size `offset`.

    mu(s) = start + s (goal - start) + offset * sin(pi s) * n,   s in [0, 1].
    sin(pi s) is 0 at both ends, so every template hits START and GOAL exactly.
    Returns shape (H, 2).
    """
    s = path_parameter(H)[:, None]
    n = lateral_direction(start, goal)
    return start + s * (goal - start) + offset * np.sin(np.pi * s) * n


def templates(offsets=OFFSETS, start=START, goal=GOAL, H=H):
    """All templates stacked. Shape (M, H, 2)."""
    return np.stack([template(o, start, goal, H) for o in offsets])


def to_interior(tau):
    """(..., H, 2) -> (..., 2(H-2)). Drops the fixed endpoints."""
    tau = np.asarray(tau)
    return tau[..., 1:-1, :].reshape(*tau.shape[:-2], -1)


def from_interior(z, start=START, goal=GOAL):
    """(..., 2(H-2)) -> (..., H, 2). Re-attaches the fixed endpoints."""
    z = np.asarray(z)
    inner = z.reshape(*z.shape[:-1], -1, 2)
    batch = inner.shape[:-2]
    s = np.broadcast_to(start, batch + (1, 2))
    g = np.broadcast_to(goal, batch + (1, 2))
    return np.concatenate([s, inner, g], axis=-2)


def path_length(tau):
    """Sum of segment lengths. (..., H, 2) -> (...)."""
    return np.linalg.norm(np.diff(tau, axis=-2), axis=-1).sum(axis=-1)

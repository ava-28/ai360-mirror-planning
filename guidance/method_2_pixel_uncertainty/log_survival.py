import numpy as np

from geometry.projection.floor_projection import cell_centers

# Proposal, Eq. (safe):  g(tau) = sum_c w_c(tau) log(1 - p_c),
#                         w_c(tau) = sigmoid((r - min_h |x_h - c|) / eps).
# This is a surrogate guidance cost. It would equal log P(path avoids every occupied cell)
# only if cell occupancies were independent with marginals p_c and w_c were 0/1; here one
# image column is dilated into ~177 cells that all describe the same event, so it is not an
# exact collision probability and lambda = 1 has no Bayesian meaning.
# The robot radius is already in p_c (the map is dilated by it), so r here only has to
# cover the gap between waypoints (~6 cm apart), not the robot.
#
# The same weighted sum sum_c w_c(tau) v_c is used for the linear soft cost (M1) with
# v_c = -p_c, so both functions take per-cell values v_c instead of p_c.
R = 0.05
EPS = 0.02
CHUNK = 4096   # cells per block, keeps memory small for big maps


def occupied_cells(p, threshold=1e-3):
    """Keep only cells that matter: log(1 - p) is ~0 elsewhere."""
    X, Y = cell_centers()
    keep = p > threshold
    return np.stack([X[keep], Y[keep]], axis=1), np.log1p(-p[keep])


def support_cells(p, support):
    """Cells chosen by the (temperature-independent) support mask instead of by p > 1e-3,
    so the set of cells that guide the sampler is the same at every temperature."""
    X, Y = cell_centers()
    return np.stack([X[support], Y[support]], axis=1), np.log1p(-p[support])


def _nearest(tau, centers):
    """Distance from each cell to its nearest waypoint, and which waypoint, per sample.
    Uses |x - c|^2 = |x|^2 + |c|^2 - 2 x.c so the heavy part is one matrix product."""
    n, H, _ = tau.shape
    x = tau.reshape(-1, 2)
    d2 = (x**2).sum(1)[:, None] + (centers**2).sum(1)[None, :] - 2 * x @ centers.T
    d2 = d2.reshape(n, H, -1)
    idx = d2.argmin(axis=1)                                     # (n, k)
    dmin = np.sqrt(np.maximum(np.take_along_axis(d2, idx[:, None], 1)[:, 0], 0))
    return dmin, idx


def log_survival(tau, centers, values, r=R, eps=EPS):
    """sum_c w_c(tau) v_c.  tau (n, H, 2) -> (n,)"""
    total = np.zeros(len(tau))
    for s in range(0, len(centers), CHUNK):
        d, _ = _nearest(tau, centers[s:s + CHUNK])
        total += (values[s:s + CHUNK] / (1 + np.exp(-(r - d) / eps))).sum(axis=1)
    return total


def log_survival_grad(tau, centers, values, r=R, eps=EPS):
    """Gradient of sum_c w_c(tau) v_c w.r.t. tau, (n, H, 2). Each cell pushes on its nearest waypoint."""
    grad = np.zeros_like(tau)
    n = len(tau)
    rows = np.arange(n)[:, None]
    for s in range(0, len(centers), CHUNK):
        c, v = centers[s:s + CHUNK], values[s:s + CHUNK]
        d, idx = _nearest(tau, c)
        d = np.maximum(d, 1e-9)
        sig = 1 / (1 + np.exp(-(r - d) / eps))
        # d/dd of w * v = -sig(1 - sig)/eps * v,   dd/dx = (x - c)/d
        coef = -sig * (1 - sig) / eps * v / d                   # (n, k)
        diff = tau[rows, idx] - c[None]                          # (n, k, 2)
        np.add.at(grad, (np.broadcast_to(rows, idx.shape), idx), coef[..., None] * diff)
    return grad

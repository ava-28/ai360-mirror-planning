"""Differentiable collision guidance for a KNOWN obstacle (oracle setting, B0).

Obstacle: a floor segment from p_a to p_b (a mirror footprint). A waypoint
x_h is unsafe when its distance d_h = dist(x_h, [p_a, p_b]) is below

    r_safe = robot_radius + half_thickness + margin.

Smooth collision cost (softplus hinge, width eps):

    c(tau) = sum_h softplus((r_safe - d_h) / eps),       log P(S | tau) := -c(tau).

Gradient w.r.t. a waypoint:   dc/dx_h = -sigmoid((r_safe - d_h)/eps) / eps * (x_h - q_h) / d_h,
q_h = closest point on the segment.

Guided score (proposal, Eq. guide), evaluated at the Tweedie estimate:

    s_hat_t(x) = s_t(x) + lambda * grad_x [ -c(tau_hat_0(x)) ]
               = s_t(x) - lambda * J(x)^T grad_tau c(tau_hat_0),

with J the Tweedie Jacobian (kept exactly; set use_jacobian=False to drop it).

For EVALUATION use `min_clearance`, an exact continuous segment-to-segment
distance, never the smooth cost above.
"""
import numpy as np

from . import trajectory as tr
from .score import tweedie, tweedie_vjp

# Default known obstacle: a 1 m wide mirror footprint across the straight path.
SEG_A = np.array([-0.5, 0.8])
SEG_B = np.array([0.5, 0.8])
ROBOT_RADIUS = 0.15
HALF_THICKNESS = 0.01
MARGIN = 0.05
R_SAFE = ROBOT_RADIUS + HALF_THICKNESS + MARGIN
EPS = 0.05


def closest_point_on_segment(p, a=SEG_A, b=SEG_B):
    """p: (..., 2) -> closest point q (..., 2)."""
    ab = b - a
    u = np.clip(((p - a) @ ab) / (ab @ ab), 0.0, 1.0)
    return a + u[..., None] * ab


def collision_cost(tau, a=SEG_A, b=SEG_B, r_safe=R_SAFE, eps=EPS):
    """c(tau). tau: (n, H, 2) -> (n,)."""
    d = np.linalg.norm(tau - closest_point_on_segment(tau, a, b), axis=-1)
    return np.logaddexp(0.0, (r_safe - d) / eps).sum(-1)


def collision_cost_grad(tau, a=SEG_A, b=SEG_B, r_safe=R_SAFE, eps=EPS):
    """grad_tau c. (n, H, 2) -> (n, H, 2)."""
    diff = tau - closest_point_on_segment(tau, a, b)
    d = np.maximum(np.linalg.norm(diff, axis=-1), 1e-9)
    sig = 1.0 / (1.0 + np.exp(-(r_safe - d) / eps))
    return (-sig / eps / d)[..., None] * diff


def guidance_term(x, t, prior, lam, start=tr.START, goal=tr.GOAL,
                  a=SEG_A, b=SEG_B, r_safe=R_SAFE, eps=EPS, use_jacobian=True):
    """lambda * grad_x log P(S | tau_hat_0(x)). x: (n, D) -> (n, D)."""
    x0_hat = tweedie(x, t, prior)
    tau_hat = tr.from_interior(x0_hat, start, goal)
    grad_tau = collision_cost_grad(tau_hat, a, b, r_safe, eps)  # (n, H, 2)
    grad_z = tr.to_interior(grad_tau)                         # endpoints are fixed
    if use_jacobian:
        grad_z = tweedie_vjp(x, t, prior, grad_z)
    return -lam * grad_z


def _segment_distance(p1, p2, a, b):
    """Distance between segments [p1, p2] (arrays (..., 2)) and [a, b]."""
    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    r, s, qp = p2 - p1, b - a, a - p1
    denom = cross(r, s)
    with np.errstate(divide="ignore", invalid="ignore"):
        tt = cross(qp, s) / denom
        uu = cross(qp, r) / denom
    hit = (denom != 0) & (tt >= 0) & (tt <= 1) & (uu >= 0) & (uu <= 1)

    def pt_seg(p, c, d):
        cd = d - c
        w = np.clip(((p - c) * cd).sum(-1) / np.maximum((cd * cd).sum(-1), 1e-12), 0, 1)
        return np.linalg.norm(p - (c + w[..., None] * cd), axis=-1)

    a_b = np.broadcast_to(a, p1.shape)
    b_b = np.broadcast_to(b, p1.shape)
    d = np.minimum.reduce([pt_seg(p1, a_b, b_b), pt_seg(p2, a_b, b_b),
                           pt_seg(a_b, p1, p2), pt_seg(b_b, p1, p2)])
    return np.where(hit, 0.0, d)


def min_clearance(tau, a=SEG_A, b=SEG_B, half_thickness=HALF_THICKNESS):
    """Exact minimum distance from the polyline tau to the obstacle surface.

    tau: (n, H, 2) -> (n,). The robot collides when this is < ROBOT_RADIUS.
    """
    d = _segment_distance(tau[:, :-1], tau[:, 1:], a, b)
    return d.min(-1) - half_thickness


def collides(tau, robot_radius=ROBOT_RADIUS, **kw):
    return min_clearance(tau, **kw) < robot_radius

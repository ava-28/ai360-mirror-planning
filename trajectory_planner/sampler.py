"""Reverse-time Euler-Maruyama sampler for the VP-SDE.

Reverse SDE (Anderson 1982; Song et al. 2021), run from t = 1 down to T_MIN:

    dx = [ -1/2 beta(t) x - beta(t) s_hat_t(x) ] dt + sqrt(beta(t)) dW_bar.

With a positive step dt going backwards in time, one Euler-Maruyama step is

    x <- x + [ 1/2 beta(t) x + beta(t) s_hat_t(x) ] dt + sqrt(beta(t) dt) z,   z ~ N(0, I),

and the last step is taken without noise. s_hat_t = s_t + guidance (or s_t alone).
The start is x_1 ~ N(0, I), which approximates p_1 (a(1) ~ 0.0066).
Endpoints are never diffused; `from_interior` re-attaches them at the end.
"""
import numpy as np

from . import trajectory as tr
from .diffusion import T_MIN, beta
from .guidance import guidance_term
from .score import score


def reverse_em(prior, n, n_steps, rng, lam=0.0, use_jacobian=True, guidance_kw=None):
    """Sample interior waypoints. Returns z (n, D)."""
    guidance_kw = guidance_kw or {}
    D = prior.means.shape[1]
    dt = (1.0 - T_MIN) / n_steps
    x = rng.standard_normal((n, D))
    for i in range(n_steps):
        t = 1.0 - i * dt
        s_hat = score(x, t, prior)
        if lam != 0.0:
            s_hat = s_hat + guidance_term(x, t, prior, lam, use_jacobian=use_jacobian, **guidance_kw)
        b = beta(t)
        x = x + (0.5 * b * x + b * s_hat) * dt
        if i < n_steps - 1:
            x = x + np.sqrt(b * dt) * rng.standard_normal(x.shape)
    return x


def sample_trajectories(prior, n, n_steps=500, seed=0, lam=0.0, use_jacobian=True,
                        start=tr.START, goal=tr.GOAL, guidance_kw=None):
    """Full trajectories (n, H, 2) with START and GOAL attached."""
    rng = np.random.default_rng(seed)
    kw = dict(guidance_kw or {}, start=start, goal=goal)
    z = reverse_em(prior, n, n_steps, rng, lam, use_jacobian, kw)
    return tr.from_interior(z, start, goal)

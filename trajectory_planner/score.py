"""Exact score of the noisy Gaussian mixture, and the Tweedie estimate.

Pushing p_0 = sum_m pi_m N(mu_m, Sigma) through the VP kernel gives

    p_t(x) = sum_m pi_m N(x; a mu_m, C_t),   C_t = a^2 Sigma + (1 - a^2) I,   a = a(t).

With Sigma = U diag(lam) U^T, C_t = U diag(c) U^T, c = a^2 lam + (1 - a^2).
Everything below is done in the rotated coordinates y = U^T x, where C_t
is diagonal.

Score:      s_t(x) = sum_m r_m(x) g_m(x),      g_m = -C_t^{-1} (x - a mu_m),
            r_m(x) = pi_m N(x; a mu_m, C_t) / p_t(x)   (responsibilities).

Hessian:    grad^2 log p_t = -C_t^{-1} + sum_m r_m g_m g_m^T - s s^T.

Tweedie:    E[x_0 | x_t] = (x + (1 - a^2) s_t(x)) / a.

Tweedie Jacobian (symmetric):  J = (I + (1 - a^2) grad^2 log p_t) / a.
"""
import numpy as np

from .diffusion import alpha


def _rotated(x, t, prior):
    """Shared pieces: rotated diffs, diagonal of C_t, log N per component."""
    a = alpha(t)
    U = prior.eigvecs
    c = a**2 * prior.eigvals + (1.0 - a**2)            # (D,)
    y = x @ U                                           # (n, D)
    nu = prior.means @ U                                # (M, D)
    diff = y[:, None, :] - a * nu[None, :, :]           # (n, M, D)
    log_norm = -0.5 * (diff**2 / c).sum(-1) - 0.5 * np.log(2 * np.pi * c).sum()
    log_w = np.log(prior.weights)[None, :] + log_norm   # (n, M)
    return a, U, c, diff, log_w


def _logsumexp(v, axis):
    m = v.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(v - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def log_prob(x, t, prior):
    """log p_t(x). x: (n, D) -> (n,)."""
    *_, log_w = _rotated(x, t, prior)
    return _logsumexp(log_w, axis=1)


def responsibilities(x, t, prior):
    """r_m(x). (n, D) -> (n, M)."""
    *_, log_w = _rotated(x, t, prior)
    return np.exp(log_w - _logsumexp(log_w, axis=1)[:, None])


def score(x, t, prior):
    """grad_x log p_t(x). (n, D) -> (n, D)."""
    a, U, c, diff, log_w = _rotated(x, t, prior)
    r = np.exp(log_w - _logsumexp(log_w, axis=1)[:, None])  # (n, M)
    g = -diff / c                                           # (n, M, D) rotated g_m
    s_rot = (r[:, :, None] * g).sum(1)                      # (n, D)
    return s_rot @ U.T


def hessian_vector(x, t, prior, v):
    """(grad^2 log p_t(x)) v, row by row. x, v: (n, D) -> (n, D)."""
    a, U, c, diff, log_w = _rotated(x, t, prior)
    r = np.exp(log_w - _logsumexp(log_w, axis=1)[:, None])
    g = -diff / c
    s_rot = (r[:, :, None] * g).sum(1)
    v_rot = v @ U
    gv = (g * v_rot[:, None, :]).sum(-1)                     # (n, M)  g_m . v
    sv = (s_rot * v_rot).sum(-1, keepdims=True)              # (n, 1)  s . v
    hv = -v_rot / c + ((r * gv)[:, :, None] * g).sum(1) - s_rot * sv
    return hv @ U.T


def tweedie(x, t, prior):
    """Posterior mean E[x_0 | x_t = x]. (n, D) -> (n, D)."""
    a = alpha(t)
    return (x + (1.0 - a**2) * score(x, t, prior)) / a


def tweedie_vjp(x, t, prior, v):
    """J^T v for J = d tweedie / dx (J is symmetric). (n, D) -> (n, D)."""
    a = alpha(t)
    return (v + (1.0 - a**2) * hessian_vector(x, t, prior, v)) / a

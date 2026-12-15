"""Analytic Gaussian mixture prior over interior waypoints.

    p_0(z) = sum_m pi_m N(z; mu_m, Sigma),   z in R^D, D = 2(H-2)

mu_m is template m (interior only). All components share one covariance

    Sigma = K kron I_2,
    K_ij = sigma^2 exp(-(s_i - s_j)^2 / (2 ell^2)) sin(pi s_i) sin(pi s_j) + jitter * delta_ij,

i.e. smooth (squared-exponential) deviations, independent in x and y, that
shrink to zero near the fixed endpoints. Sharing Sigma makes the noisy
score cheap: one eigendecomposition serves every component and every t.
"""
from dataclasses import dataclass

import numpy as np

from . import trajectory as tr


@dataclass
class GMMPrior:
    means: np.ndarray    # (M, D)
    weights: np.ndarray  # (M,)
    cov: np.ndarray      # (D, D)
    eigvals: np.ndarray  # (D,)    Sigma = U diag(eigvals) U^T
    eigvecs: np.ndarray  # (D, D)  columns of U


def smooth_kernel(H=tr.H, sigma=0.15, ell=0.2, jitter=1e-4):
    """Interior covariance K. Shape (H-2, H-2)."""
    s = tr.path_parameter(H)[1:-1]
    bump = np.sin(np.pi * s)
    K = sigma**2 * np.exp(-((s[:, None] - s[None, :]) ** 2) / (2 * ell**2))
    K = K * bump[:, None] * bump[None, :]
    return K + jitter * np.eye(len(s))


def make_prior(offsets=tr.OFFSETS, weights=None, start=tr.START, goal=tr.GOAL,
               H=tr.H, sigma=0.15, ell=0.2, jitter=1e-4):
    M = len(offsets)
    if weights is None:
        weights = np.full(M, 1.0 / M)
    weights = np.asarray(weights, dtype=float)
    assert np.isclose(weights.sum(), 1.0)

    means = tr.to_interior(tr.templates(offsets, start, goal, H))  # (M, D)
    cov = np.kron(smooth_kernel(H, sigma, ell, jitter), np.eye(2))  # (D, D)
    eigvals, eigvecs = np.linalg.eigh(cov)
    return GMMPrior(means, weights, cov, eigvals, eigvecs)


def sample_prior(prior, n, rng):
    """Exact samples from p_0. Returns z (n, D) and component labels (n,)."""
    labels = rng.choice(len(prior.weights), size=n, p=prior.weights)
    eps = rng.standard_normal((n, prior.means.shape[1]))
    z = prior.means[labels] + (eps * np.sqrt(prior.eigvals)) @ prior.eigvecs.T
    return z, labels

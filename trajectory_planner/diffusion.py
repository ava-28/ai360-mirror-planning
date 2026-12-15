"""Variance-preserving (VP) forward diffusion, Song et al. (2021).

    dx = -1/2 beta(t) x dt + sqrt(beta(t)) dW,   t in [0, 1],
    beta(t) = beta_min + t (beta_max - beta_min).

Its transition kernel is Gaussian:

    x_t | x_0 ~ N(a(t) x_0, (1 - a(t)^2) I),
    a(t) = exp(-1/2 int_0^t beta) = exp(-1/2 (beta_min t + 1/2 (beta_max - beta_min) t^2)).

Notation: a(t) is the MEAN COEFFICIENT. In the proposal's DDPM notation
a(t) = sqrt(abar_t), so abar_t = a(t)^2 and 1 - abar_t = 1 - a(t)^2.
"""
import numpy as np

BETA_MIN = 0.1
BETA_MAX = 20.0
T_MIN = 1e-3  # sampling stops here; p_{T_MIN} is a slightly blurred p_0


def beta(t):
    return BETA_MIN + t * (BETA_MAX - BETA_MIN)


def alpha(t):
    """Mean coefficient a(t) = sqrt(abar_t)."""
    return np.exp(-0.5 * (BETA_MIN * t + 0.5 * (BETA_MAX - BETA_MIN) * t**2))


def noise_std(t):
    """sqrt(1 - a(t)^2)."""
    return np.sqrt(1.0 - alpha(t) ** 2)


def forward_sample(x0, t, rng):
    """Draw x_t | x_0. x0: (n, D). Returns x_t (n, D) and the noise eps (n, D)."""
    eps = rng.standard_normal(x0.shape)
    return alpha(t) * x0 + noise_std(t) * eps, eps

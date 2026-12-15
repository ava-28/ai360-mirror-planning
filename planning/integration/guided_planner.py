import numpy as np

from trajectory_planner import trajectory as tr
from trajectory_planner.diffusion import T_MIN, beta
from trajectory_planner.score import score, tweedie, tweedie_vjp

# Reverse-time Euler-Maruyama from trajectory_planner, with the guidance gradient passed
# in as a function, so any safety term (oracle segment, log-survival map, ...) can be used.
#   s_hat(x) = s_t(x) + lam * J(x)^T grad_tau log P(S | tau_hat_0(x))
# The validated planner itself is not changed.


def sample(prior, log_safety_grad, lam, n=16, n_steps=500, seed=0):
    rng = np.random.default_rng(seed)
    dt = (1.0 - T_MIN) / n_steps
    x = rng.standard_normal((n, prior.means.shape[1]))
    for i in range(n_steps):
        t = 1.0 - i * dt
        s = score(x, t, prior)
        if lam:
            tau_hat = tr.from_interior(tweedie(x, t, prior))
            g = tr.to_interior(log_safety_grad(tau_hat))     # endpoints stay fixed
            s = s + lam * tweedie_vjp(x, t, prior, g)
        b = beta(t)
        x = x + (0.5 * b * x + b * s) * dt
        if i < n_steps - 1:
            x = x + np.sqrt(b * dt) * rng.standard_normal(x.shape)
    return tr.from_interior(x)

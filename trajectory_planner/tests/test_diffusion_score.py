import numpy as np

from trajectory_planner import diffusion as df
from trajectory_planner import score as sc
from trajectory_planner.prior import make_prior, sample_prior

TIMES = [0.005, 0.05, 0.3, 0.7, 1.0]


def _test_points(prior, t, n=4, seed=0):
    rng = np.random.default_rng(seed)
    z0, _ = sample_prior(prior, n, rng)
    xt, _ = df.forward_sample(z0, t, rng)
    return xt


def test_alpha_matches_integral_of_beta():
    for t in TIMES:
        grid = np.linspace(0, t, 20001)
        integral = np.trapezoid(df.beta(grid), grid)
        assert np.isclose(df.alpha(t), np.exp(-0.5 * integral), rtol=1e-8)


def test_forward_moments():
    rng = np.random.default_rng(0)
    x0 = np.full((200000, 1), 2.0)
    t = 0.4
    xt, _ = df.forward_sample(x0, t, rng)
    assert abs(xt.mean() - 2.0 * df.alpha(t)) < 0.01
    assert abs(xt.var() - (1 - df.alpha(t) ** 2)) < 0.01


def test_score_matches_finite_differences():
    prior = make_prior()
    D = prior.means.shape[1]
    h = 1e-5
    for t in TIMES:
        x = _test_points(prior, t)
        s = sc.score(x, t, prior)
        fd = np.zeros_like(x)
        for k in range(D):
            e = np.zeros(D)
            e[k] = h
            fd[:, k] = (sc.log_prob(x + e, t, prior) - sc.log_prob(x - e, t, prior)) / (2 * h)
        rel = np.abs(s - fd).max() / np.abs(fd).max()
        assert rel < 1e-5, (t, rel)


def test_score_single_gaussian_closed_form():
    prior = make_prior(offsets=[0.0], weights=[1.0])
    t = 0.2
    a = df.alpha(t)
    C = a**2 * prior.cov + (1 - a**2) * np.eye(prior.cov.shape[0])
    x = _test_points(prior, t)
    expected = -np.linalg.solve(C, (x - a * prior.means[0]).T).T
    assert np.allclose(sc.score(x, t, prior), expected, rtol=1e-8, atol=1e-8)


def test_hessian_vector_and_tweedie_vjp():
    prior = make_prior()
    rng = np.random.default_rng(3)
    h = 1e-5
    for t in [0.05, 0.3, 0.8]:
        x = _test_points(prior, t)
        v = rng.standard_normal(x.shape)
        fd_h = (sc.score(x + h * v, t, prior) - sc.score(x - h * v, t, prior)) / (2 * h)
        hv = sc.hessian_vector(x, t, prior, v)
        assert np.abs(hv - fd_h).max() / np.abs(fd_h).max() < 1e-5
        fd_j = (sc.tweedie(x + h * v, t, prior) - sc.tweedie(x - h * v, t, prior)) / (2 * h)
        jv = sc.tweedie_vjp(x, t, prior, v)  # J symmetric, so J^T v = J v
        assert np.abs(jv - fd_j).max() / np.abs(fd_j).max() < 1e-5


def test_tweedie_is_identity_at_small_t():
    prior = make_prior()
    z0, _ = sample_prior(prior, 5, np.random.default_rng(4))
    assert np.abs(sc.tweedie(z0, 1e-6, prior) - z0).max() < 1e-3

import numpy as np

from trajectory_planner import trajectory as tr
from trajectory_planner.prior import make_prior, sample_prior


def test_templates_hit_endpoints():
    mus = tr.templates()
    assert mus.shape == (len(tr.OFFSETS), tr.H, 2)
    assert np.allclose(mus[:, 0], tr.START, atol=1e-12)
    assert np.allclose(mus[:, -1], tr.GOAL, atol=1e-12)


def test_template_peak_offset():
    # sin(pi s) peaks at s = 1/2 with value 1; for H even the peak is between
    # two waypoints, so check the lateral offset against sin(pi s_h) directly.
    s = tr.path_parameter()
    mu = tr.template(0.6)
    lateral = (mu - tr.template(0.0)) @ tr.lateral_direction()
    assert np.allclose(lateral, 0.6 * np.sin(np.pi * s))


def test_interior_roundtrip():
    rng = np.random.default_rng(0)
    tau = rng.standard_normal((7, tr.H, 2))
    tau[:, 0], tau[:, -1] = tr.START, tr.GOAL
    z = tr.to_interior(tau)
    assert z.shape == (7, 2 * (tr.H - 2))
    assert np.array_equal(tr.from_interior(z), tau)


def test_prior_covariance_is_valid():
    prior = make_prior()
    D = 2 * (tr.H - 2)
    assert prior.cov.shape == (D, D)
    assert np.allclose(prior.cov, prior.cov.T)
    assert prior.eigvals.min() > 0
    assert np.allclose(prior.eigvecs @ np.diag(prior.eigvals) @ prior.eigvecs.T, prior.cov)


def test_prior_samples_match_moments():
    prior = make_prior()
    z, labels = sample_prior(prior, 20000, np.random.default_rng(1))
    freq = np.bincount(labels, minlength=len(prior.weights)) / len(labels)
    assert np.abs(freq - prior.weights).max() < 0.02
    resid = z - prior.means[labels]
    emp_var = resid.var(0)
    assert np.abs(emp_var / np.diag(prior.cov) - 1).max() < 0.1
    tau = tr.from_interior(z)
    assert np.all(tau[:, 0] == tr.START) and np.all(tau[:, -1] == tr.GOAL)

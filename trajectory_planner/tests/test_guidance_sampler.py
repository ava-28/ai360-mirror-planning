import numpy as np

from trajectory_planner import guidance as gd
from trajectory_planner import trajectory as tr
from trajectory_planner.prior import make_prior, sample_prior
from trajectory_planner.sampler import sample_trajectories
from trajectory_planner.score import responsibilities


def test_cost_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    tau = tr.templates()[:, :, :] + 0.05 * rng.standard_normal((len(tr.OFFSETS), tr.H, 2))
    g = gd.collision_cost_grad(tau)
    h = 1e-6
    fd = np.zeros_like(tau)
    for i in range(tr.H):
        for j in range(2):
            e = np.zeros_like(tau)
            e[:, i, j] = h
            fd[:, i, j] = (gd.collision_cost(tau + e) - gd.collision_cost(tau - e)) / (2 * h)
    assert np.abs(g - fd).max() < 1e-5 * max(1.0, np.abs(fd).max())


def test_min_clearance_hand_cases():
    # vertical line through the obstacle centre: crosses it -> clearance = -half_thickness
    straight = tr.template(0.0)[None]
    assert np.isclose(gd.min_clearance(straight)[0], -gd.HALF_THICKNESS)
    # vertical line at x = 1.0 passes 0.5 m to the right of the segment end (0.5, 0.8)
    line = np.stack([np.full(tr.H, 1.0), np.linspace(-1.5, 2.5, tr.H)], -1)[None]
    assert np.isclose(gd.min_clearance(line)[0], 0.5 - gd.HALF_THICKNESS)


def test_sampled_trajectories_have_fixed_endpoints():
    prior = make_prior()
    for lam in [0.0, 1.0]:
        tau = sample_trajectories(prior, 50, n_steps=100, seed=0, lam=lam)
        assert np.all(tau[:, 0] == tr.START) and np.all(tau[:, -1] == tr.GOAL)


def test_reproducible_with_fixed_seed():
    prior = make_prior()
    a = sample_trajectories(prior, 20, n_steps=100, seed=7, lam=1.0)
    b = sample_trajectories(prior, 20, n_steps=100, seed=7, lam=1.0)
    c = sample_trajectories(prior, 20, n_steps=100, seed=8, lam=1.0)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_unguided_sampler_recovers_mode_frequencies():
    prior = make_prior()
    n = 1000
    tau = sample_trajectories(prior, n, n_steps=200, seed=1)
    modes = responsibilities(tr.to_interior(tau), 1e-6, prior).argmax(1)
    freq = np.bincount(modes, minlength=len(prior.weights)) / n
    assert 0.5 * np.abs(freq - prior.weights).sum() < 0.06


def test_guidance_reduces_collisions():
    prior = make_prior()
    base = gd.collides(sample_trajectories(prior, 300, n_steps=200, seed=2)).mean()
    guided = gd.collides(sample_trajectories(prior, 300, n_steps=200, seed=2, lam=1.0)).mean()
    assert base > 0.3
    assert guided < 0.5 * base

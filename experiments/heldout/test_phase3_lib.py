# Tests for experiments/heldout/phase3_lib.py (pure statistics, no data needed).
#   python -m pytest experiments/heldout/test_phase3_lib.py -q
import itertools

import numpy as np
import pytest
from scipy import stats

from experiments.heldout import phase3_lib as L


def brute_force(k):
    vals = [int(np.dot(s, k)) for s in itertools.product([-1, 1], repeat=len(k))]
    return np.array(vals)


@pytest.mark.parametrize("k", [[1, -2, 0, 3, 3, -1], [16, -16, 5, 0, 0, 2, 2, -7], [1, 1, 1, 1, 1], [0, 0], [4, -4, 4]])
def test_exact_signflip_matches_enumeration(k):
    k = np.array(k)
    v = brute_force(k)
    s = int(k.sum())
    assert L.signflip_exact_p(k, "less") == pytest.approx(np.mean(v <= s), abs=1e-12)
    assert L.signflip_exact_p(k, "greater") == pytest.approx(np.mean(v >= s), abs=1e-12)
    assert L.signflip_exact_p(k, "two-sided") == pytest.approx(min(1, np.mean(np.abs(v) >= abs(s))), abs=1e-12)
    vals, probs = L.signflip_exact(k)
    assert probs.sum() == pytest.approx(1.0)


def test_exact_signflip_large_n_agrees_with_mc():
    rng = np.random.default_rng(0)
    k = rng.choice(np.arange(-16, 17), size=300, p=None) * (rng.random(300) < 0.1)
    signs = rng.choice([-1.0, 1.0], size=(200000, len(k)))
    mc = np.mean(signs @ k <= k.sum())
    assert L.signflip_exact_p(k, "less") == pytest.approx(mc, abs=0.004)


def test_mc_p_reproduces_phase2_convention():
    d = np.array([-0.0625, 0, 0, 0.125, -0.25, 0])
    signs = np.random.default_rng(1).choice([-1.0, 1.0], size=(1000, len(d)))
    tstar = signs @ d / len(d)
    expect = (1 + np.sum(tstar <= d.mean() + 1e-12)) / 1001
    assert L.signflip_mc_p(d, signs, "less") == pytest.approx(expect)


def test_n_one_sided_formula_and_power():
    n = L.n_one_sided(0.01, 0.116, alpha=0.025, power=0.9)
    z = ((stats.norm.ppf(0.975) + stats.norm.ppf(0.9)) * 0.116 / 0.01) ** 2
    assert abs(n - z) < 5                      # t correction adds about 1-2 scenes at this size
    assert L.power_t(0.01, 0.116, n) >= 0.9 > L.power_t(0.01, 0.116, n - 1)


def test_joint_power_independence_and_bounds():
    p_ind = L.power_joint(1, 2, 1, 3, 0.0, 100)
    assert p_ind == pytest.approx(L.power_z(1, 2, 100) * L.power_z(1, 3, 100), abs=1e-4)
    p_pos = L.power_joint(1, 2, 1, 3, 0.6, 100)
    assert p_pos > p_ind and p_pos <= min(L.power_z(1, 2, 100), L.power_z(1, 3, 100)) + 1e-9
    n = L.n_joint(1, 20, 1, 30, 0.3)
    assert L.power_joint(1, 20, 1, 30, 0.3, n) >= 0.9 > L.power_joint(1, 20, 1, 30, 0.3, n - 1)


def test_tilting_hits_moments_and_keeps_support():
    rng = np.random.default_rng(2)
    dC = rng.choice([-2, -1, 0, 0, 0, 0, 1, 3], size=400) / 16
    dE = rng.normal(-0.02, 0.15, 400) + 0.3 * dC
    w = L.tilt_moments(dC, dE, -0.01, -0.01, vC=1.25 * dC.var(), vE=1.25 * dE.var())
    assert w @ dC == pytest.approx(-0.01, abs=1e-8)
    assert w @ dE == pytest.approx(-0.01, abs=1e-8)
    assert w @ dC ** 2 - (w @ dC) ** 2 == pytest.approx(1.25 * dC.var(), rel=1e-6)
    assert (w > 0).all() and w.sum() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        L.tilt_moments(dC, dE, -1.0, 0.0)       # outside the hull of observed collision differences


def test_holm_matches_definition():
    p = np.array([0.01, 0.04, 0.03, 0.2])
    assert np.allclose(L.holm(p), [0.04, 0.09, 0.09, 0.2])


def test_johnson_t_reduces_to_t_for_symmetric_data():
    d = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, -0.5, 0.5])
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    assert L.johnson_t(d) == pytest.approx(t, abs=1e-12)
    skew = np.array([0.0, 0.1, 0.0, 0.2, 3.0, 0.1, 0.0, 0.05])
    assert L.johnson_t(skew) > skew.mean() / (skew.std(ddof=1) / np.sqrt(len(skew)))


def test_johnson_t_is_non_monotone_reviewer_counterexample():
    # review 2: D = 0.11 w.p. 0.99, -0.89 w.p. 0.01 has mean 0.10 > margin 0.05, yet Johnson's statistic is very negative
    rng = np.random.default_rng(3)
    d = np.where(rng.random(200000) < 0.99, 0.11, -0.89)
    assert d.mean() > 0.09
    assert L.johnson_t(d, 0.05) < -5                          # would "reject" NI although the cost is 10 cm
    t = (d.mean() - 0.05) / (d.std(ddof=1) / np.sqrt(len(d)))
    assert t > 5                                              # the plain t correctly does not reject


def test_joint_power_separate_alphas():
    p_same = L.power_joint(1, 20, 1, 30, 0.0, 2000, alpha=0.025)
    p_strict = L.power_joint(1, 20, 1, 30, 0.0, 2000, alpha=0.025, alpha_E=0.005)
    assert p_strict < p_same
    assert p_strict == pytest.approx(L.power_z(1, 20, 2000, 0.025) * L.power_z(1, 30, 2000, 0.005), abs=1e-4)
    assert L.power_joint(1, 20, 0, 30, 0.0, 2000, alpha_E=0.005) <= 0.005 + 1e-12


def test_bounded_evalue_validity_under_rare_catastrophe_null():
    # mean-zero null that breaks the sign-flip test (review 2): many -1/16, rare +1
    rng = np.random.default_rng(4)
    pi, n, sims = 0.06, 1500, 4000
    vals, probs = np.array([0.0, -1 / 16, 1.0]), np.array([1 - pi, pi * 16 / 17, pi / 17])
    d = rng.choice(vals, size=(sims, n), p=probs)
    rej = np.mean(L.bounded_mean_evalue(d) >= 40)
    assert rej <= 0.025 + 3 * np.sqrt(0.025 * 0.975 / sims)
    # and it has power when the mean is clearly negative
    d1 = rng.choice(np.array([0.0, -1.0, 1.0]), size=(500, 3000), p=[0.9, 0.06, 0.04])
    assert np.mean(L.bounded_mean_evalue(d1) >= 40) > 0.5


def test_bounded_evalue_formula():
    d = np.array([-0.5, 0.25, 0.0])
    lam = (0.5,)
    assert L.bounded_mean_evalue(d, lams=lam) == pytest.approx(1.25 * 0.875 * 1.0)
    assert L.bounded_mean_evalue(d * 2, lams=lam, bound=2.0) == pytest.approx(1.25 * 0.875)
    with pytest.raises(ValueError):
        L.bounded_mean_evalue(np.array([1.5]))


def test_joint_power_nonpositive_path_effect_is_bivariate():
    # review 3: dE <= 0 must still be the joint probability (product under independence)
    pj = L.power_joint(1, 20, 0.0, 30, 0.0, 2000, alpha=0.025, alpha_E=0.005)
    assert pj == pytest.approx(L.power_z(1, 20, 2000, 0.025) * 0.005, rel=1e-3)
    pj = L.power_joint(1, 20, -0.5, 30, 0.3, 2000, alpha=0.025, alpha_E=0.005)
    assert 0 < pj < 0.005


def test_shifted_bounded_evalue_validity_and_inputs():
    rng = np.random.default_rng(5)
    # null at the NI boundary mu0 = 0.05 with a rare 5 m outlier: the t-test fails here, the e-test may not
    p_out = 0.001 / 4.951
    sims, n = 4000, 4000
    x = np.where(rng.random((sims, n)) < p_out, 5.0, 0.049)
    assert abs(x.mean() - 0.05) < 2e-4
    rej = np.mean(L.bounded_mean_reject(x, 5.0, 0.05))
    assert rej <= 0.025 + 3 * np.sqrt(0.025 * 0.975 / sims)
    tstat = (x.mean(1) - 0.05) / (x.std(1, ddof=1) / np.sqrt(n) + 1e-300)
    assert np.mean(tstat <= -2.576) > 0.3            # the t-test rejects this null often (review 3 counterexample)
    for bad in [dict(bound=0.0), dict(bound=1.0, mu0=1.0), dict(bound=1.0, lams=(1.0,))]:
        with pytest.raises(ValueError):
            L.bounded_mean_log_evalue(np.zeros(3), **bad)
    with pytest.raises(ValueError):
        L.bounded_mean_log_evalue(np.array([np.nan]), 1.0)


def test_upper_bound_agrees_with_test():
    rng = np.random.default_rng(6)
    for _ in range(20):
        d = np.clip(rng.normal(rng.uniform(-0.03, 0.03), 0.2, 800), -1, 1)
        U = L.bounded_mean_upper_bound(d, 1.0)
        for m in [-0.02, 0.0, 0.01, 0.05]:
            if abs(U - m) > 1e-5:
                assert bool(L.bounded_mean_reject(d, 1.0, m)) == (U < m)


def test_graph_procedure_equals_holm_and_fixed_sequence():
    a = 0.025
    holm_w = {"A": 0.5, "B": 0.5}
    holm_g = {"A": {"B": 1.0}, "B": {"A": 1.0}}
    rng = np.random.default_rng(3)
    for _ in range(500):
        p = rng.uniform(0, 0.06, 2)
        le = {"A": -np.log(p[0]), "B": -np.log(p[1])}
        rej, _ = L.graph_procedure(le, holm_w, holm_g, a)
        lo, hi = sorted(p)                                   # Holm on two p-values
        exp = set()
        if lo <= a / 2:
            exp.add("A" if p[0] == lo else "B")
            if hi <= a:
                exp.add("B" if p[0] == lo else "A")
        assert rej == exp
        fs_rej, _ = L.graph_procedure(le, {"A": 1.0}, {"A": {"B": 1.0}}, a)
        assert fs_rej == ({"A", "B"} if p[0] <= a and p[1] <= a else ({"A"} if p[0] <= a else set()))


def test_graph_procedure_fwer_under_global_null_any_dependence():
    # exact under independence: for p-values uniform under H0, P(any rejection) <= alpha for the safety-chain graph
    a = 0.025
    w = {"A": 0.8, "B": 0.2}
    g = {"A": {"H2": 1.0}, "H2": {"H3": 1.0}, "H3": {"B": 1.0}, "B": {"A": 1.0}}
    rng = np.random.default_rng(5)
    hits, N = 0, 200000
    for p in rng.uniform(size=(N, 4)):
        le = dict(zip(["A", "B", "H2", "H3"], -np.log(p)))
        hits += bool(L.graph_procedure(le, w, g, a)[0])
    assert hits / N <= a + 3 * np.sqrt(a * (1 - a) / N)
    with pytest.raises(ValueError):
        L.graph_procedure({"A": 1.0, "B": 1.0}, {"A": 0.7, "B": 0.6}, {}, a)

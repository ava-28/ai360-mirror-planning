# python tests/test_calibration.py   (or pytest tests/)
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibration.metrics.calibration_metrics import ece, sigmoid
from calibration.temperature_scaling.temperature import fit_temperature, nll_and_derivatives
from perception.evaluation.seg_metrics import auroc


def make_data(true_T, n=500_000, seed=0):
    # labels drawn from sigmoid(z); the model reports logits z * true_T,
    # so dividing by true_T recovers perfectly calibrated probabilities
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 2.5, n)
    y = (rng.random(n) < sigmoid(z)).astype(float)
    return z * true_T, y


def test_recovers_known_temperature():
    for true_T in [0.25, 0.5, 1.0, 2.0, 4.0]:
        logits, y = make_data(true_T)
        T = fit_temperature(logits, y)
        assert abs(T / true_T - 1) < 0.02, (true_T, T)


def test_derivatives_match_finite_differences():
    logits, y = make_data(2.0, n=20_000)
    h = 1e-5
    for beta in [0.3, 1.0, 2.5]:
        f, g, hess = nll_and_derivatives(beta, logits, y)
        fp, gp, _ = nll_and_derivatives(beta + h, logits, y)
        fm, gm, _ = nll_and_derivatives(beta - h, logits, y)
        assert abs(g - (fp - fm) / (2 * h)) < 1e-6
        assert abs(hess - (gp - gm) / (2 * h)) < 1e-5


def test_ece_small_when_calibrated_large_when_not():
    logits, y = make_data(1.0)
    assert ece(sigmoid(logits), y) < 0.01
    assert ece(sigmoid(logits * 4), y) > 0.05     # overconfident


def test_threshold_does_not_depend_on_temperature():
    logits, _ = make_data(1.0, n=10_000)
    for T in [0.25, 4.0]:
        assert np.array_equal(sigmoid(logits / T) > 0.5, logits > 0)


def test_auroc():
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

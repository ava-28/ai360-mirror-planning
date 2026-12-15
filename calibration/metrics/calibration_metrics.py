import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def nll(probs, labels, eps=1e-7):
    p = np.clip(probs, eps, 1 - eps)
    return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p)))


def brier(probs, labels):
    return float(np.mean((probs - labels) ** 2))


def reliability_bins(probs, labels, n_bins=15):
    """Equal-width bins on [0, 1]. Returns mean confidence, observed frequency and count per bin."""
    probs, labels = probs.ravel(), labels.ravel()
    which = np.minimum((probs * n_bins).astype(int), n_bins - 1)
    count = np.bincount(which, minlength=n_bins)
    conf = np.bincount(which, weights=probs, minlength=n_bins) / np.maximum(count, 1)
    freq = np.bincount(which, weights=labels, minlength=n_bins) / np.maximum(count, 1)
    return conf, freq, count


def ece(probs, labels, n_bins=15):
    # expected calibration error for the positive (mirror) class
    conf, freq, count = reliability_bins(probs, labels, n_bins)
    return float(np.sum(count * np.abs(conf - freq)) / count.sum())


def column_level(probs, masks):
    """What the floor projection uses: m_u = max_v q_uv per image column,
    and whether that column actually contains mirror pixels."""
    return probs.max(axis=1), masks.any(axis=1)

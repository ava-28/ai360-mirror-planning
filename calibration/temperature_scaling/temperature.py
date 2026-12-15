import numpy as np


def nll_and_derivatives(beta, logits, labels):
    """Mean binary NLL of sigmoid(beta * logit) and its first two derivatives in beta.

    NLL(beta)   = mean[ log(1 + e^{beta l}) - y beta l ]
    NLL'(beta)  = mean[ (sigmoid(beta l) - y) l ]
    NLL''(beta) = mean[ sigmoid(beta l)(1 - sigmoid(beta l)) l^2 ]  >= 0, so NLL is convex in beta
    """
    z = beta * logits
    p = 1 / (1 + np.exp(-z))
    nll = np.mean(np.logaddexp(0, z) - labels * z)
    grad = np.mean((p - labels) * logits)
    hess = np.mean(p * (1 - p) * logits**2)
    return nll, grad, hess


def fit_temperature(logits, labels, max_pixels=4_000_000, seed=0, iters=50):
    """Fit T for p = sigmoid(logit / T) by minimising validation NLL (Newton's method on beta = 1/T)."""
    logits = np.asarray(logits, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.float64).ravel()
    if len(logits) > max_pixels:
        # a random subset of pixels is plenty for one parameter, and keeps memory down
        idx = np.random.default_rng(seed).choice(len(logits), max_pixels, replace=False)
        logits, labels = logits[idx], labels[idx]

    beta = 1.0
    for _ in range(iters):
        _, g, h = nll_and_derivatives(beta, logits, labels)
        step = g / max(h, 1e-12)
        beta = max(beta - step, 1e-3)
        if abs(step) < 1e-7:
            break
    return 1.0 / beta

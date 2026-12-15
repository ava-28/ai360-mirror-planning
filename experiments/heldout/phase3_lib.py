# Phase 3 statistical library (read-only on existing held-out runs). See results/heldout/phase3_power_design/SPEC.md.
# No simulation of environments or trajectories: only statistics on saved per-trajectory outcomes.
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

OUT = Path("results/heldout")
CONDS = ["noise_0.05", "blur_2", "clean"]
METHODS = ["M2A@0.5", "B3A@0.5", "M2D@0.05", "B3D@0.05"]
LAMS = [0.5, 1, 2]
K_TRAJ = 16
# numpy 2.x + macOS Accelerate emits spurious FP warnings in matmul (results verified finite and equal to einsum)
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)


def run_dir(cond, method, lam):
    return OUT / "runs" / cond / method.replace("@", "_pi") / f"lam{lam:g}_steps500"


def _stratum(m):
    # identical to experiments.U1.u1_config.stratum (kept local so this library has no planner imports)
    if not m["has_mirror"]:
        return "free"
    return "floor" if m["mirror"]["bottom_z"] == 0 else "raised"


def load_data(lams=LAMS, conds=CONDS, methods=METHODS):
    """Per-trajectory collision and path arrays (eligible scenes, floor block first) for every run."""
    scenes = Path("results/heldout_freeze/scenes.txt").read_text().split()
    meta = {json.loads(l)["scene_id"]: json.loads(l) for l in open("data/metadata/test.jsonl")}
    strat = np.array([_stratum(meta[s]) for s in scenes])

    def table(cond, method, lam):
        df = pd.read_csv(run_dir(cond, method, lam) / "per_trajectory.csv")
        piv = lambda col: df.pivot(index="scene", columns="traj", values=col).reindex(scenes).to_numpy(float)
        return piv("collided"), piv("path_length"), df.groupby("scene").goal_blocked.first().reindex(scenes).to_numpy(bool)

    _, pl_b1, blocked = table("none", "B1", 0.0)
    elig = (strat != "free") & ~blocked
    floor = np.where(elig & (strat == "floor"))[0]
    raised = np.where(elig & (strat == "raised"))[0]
    keep = np.concatenate([floor, raised])
    traj = {}
    for c in conds:
        for m in methods:
            for l in lams:
                coll, pl, _ = table(c, m, l)
                traj[(c, m, l, "C")] = coll[keep]
                traj[(c, m, l, "P")] = pl[keep]
    return {"scenes": [scenes[i] for i in keep], "stratum": np.array(["floor"] * len(floor) + ["raised"] * len(raised)),
            "nf": len(floor), "nr": len(raised), "traj": traj, "pl_b1": pl_b1[keep],
            "n_free": int((strat == "free").sum()), "n_blocked": int(((strat != "free") & blocked).sum())}


def scene_means(data):
    return {k: v.mean(1) for k, v in data["traj"].items()}


# ------------------------------------------------------------------ sign-flip tests
def signflip_exact(k):
    """Exact sign-flip distribution of S = sum s_i k_i for integer k (signs iid ±1).
    Returns (support values, probabilities). Ties (k = 0) contribute nothing."""
    k = np.abs(np.asarray(k, dtype=np.int64))
    k = k[k != 0]
    vals, probs = np.array([0]), np.array([1.0])
    for a in np.unique(k):
        m = int((k == a).sum())
        b = np.arange(m + 1)
        v = a * (2 * b - m)                      # sum of m signed copies of a
        p = stats.binom.pmf(b, m, 0.5)
        # convolve (vals, probs) with (v, p): v is an arithmetic grid with step 2a
        lo = vals.min() + v.min()
        hi = vals.max() + v.max()
        out = np.zeros(hi - lo + 1)
        for vi, pi in zip(v, p):
            out[vals - lo + vi] += probs * pi
        nz = np.nonzero(out > 0)[0]
        vals, probs = lo + nz, out[nz]
    return vals, probs


def signflip_exact_p(k, alternative="less"):
    """Exact sign-flip p-value for integer paired differences k. 'less': A lower; 'two-sided': |S*| >= |S|."""
    k = np.asarray(k, dtype=np.int64)
    s = int(k.sum())
    vals, probs = signflip_exact(k)
    if alternative == "less":
        return float(probs[vals <= s].sum())
    if alternative == "greater":
        return float(probs[vals >= s].sum())
    return float(min(1.0, probs[np.abs(vals) >= abs(s)].sum()))


def signflip_mc_p(d, signs, alternative="less"):
    """Monte Carlo sign-flip with the Phase 2 conventions ((1 + count) / (B + 1), tolerance 1e-12)."""
    d = np.asarray(d, float)
    t = d.mean()
    tstar = signs @ d / len(d)
    B = len(signs)
    if alternative == "less":
        return float((1 + np.sum(tstar <= t + 1e-12)) / (B + 1))
    return float((1 + np.sum(np.abs(tstar) >= abs(t) - 1e-12)) / (B + 1))


def signflip_z(d):
    """Normal approximation to the sign-flip distribution: z = sum d / sqrt(sum d^2). Returns z (negative = A lower)."""
    d = np.asarray(d, float)
    ss = np.sqrt((d ** 2).sum(-1))
    return np.where(ss > 0, d.sum(-1) / np.where(ss > 0, ss, 1), 0.0)


def paired_t(d):
    d = np.asarray(d, float)
    n = d.shape[-1]
    sd = d.std(-1, ddof=1)
    return np.where(sd > 0, d.mean(-1) / np.where(sd > 0, sd, 1) * np.sqrt(n), 0.0)


def johnson_t(d, mu0=0.0):
    """Johnson (1978) skewness-corrected one-sample t statistic for H0: mean = mu0 (refer to t, n-1 df).
    NOT used for decisions: the statistic is non-monotone in the sample mean under negative skewness, so it can reject
    a non-inferiority null whose true mean is well beyond the margin (independent review 2, finding 1). Kept only to
    reproduce the superseded simulation columns."""
    d = np.asarray(d, float)
    n = len(d)
    m, s2 = d.mean(), d.var(ddof=1)
    mu3 = n / ((n - 1) * (n - 2)) * np.sum((d - m) ** 3)
    num = (m - mu0) + mu3 / (6 * s2 * n) + mu3 / (3 * s2 ** 2) * (m - mu0) ** 2
    return num / np.sqrt(s2 / n)


BET_LAMS = (0.25, 0.5, 0.75)         # fixed betting fractions (frozen with the protocol)


def bounded_mean_log_evalue(d, bound, mu0=0.0, lams=BET_LAMS):
    """log of an exact e-value against H0: E[d] >= mu0, for i.i.d. d in [-bound, bound], mu0 in (-bound, bound).
    E = mean_k prod_i (1 - lam_k (d_i - mu0) / (bound - mu0)),  lam_k in [0, 1) fixed in advance.
    Each factor is >= 0 (d_i - mu0 <= bound - mu0) and has expectation 1 - lam_k (E[d] - mu0)/(bound - mu0) <= 1
    under H0; by independence E[product] <= 1, an average of e-values is an e-value, and Markov's inequality gives
    P(E >= 1/alpha) <= alpha for every n and every H0 distribution. Vectorised over leading axes of d."""
    bound = float(bound)
    if not np.isfinite(bound) or bound <= 0:
        raise ValueError("bound must be positive and finite")
    if not -bound < mu0 < bound:
        raise ValueError("mu0 must lie strictly inside (-bound, bound)")
    lams = tuple(float(l) for l in lams)
    if not all(0 <= l < 1 for l in lams):
        raise ValueError("betting fractions must lie in [0, 1)")
    x = np.asarray(d, float)
    if not np.all(np.isfinite(x)):
        raise ValueError("non-finite values")
    if np.any(np.abs(x) > bound * (1 + 1e-12)):
        raise ValueError("values outside the declared bound")
    y = (x - mu0) / (bound - mu0)                  # <= 1
    logs = np.stack([np.sum(np.log1p(-l * y), axis=-1) for l in lams])
    m = logs.max(axis=0)
    return m + np.log(np.mean(np.exp(logs - m), axis=0))


def bounded_mean_reject(d, bound, mu0=0.0, alpha=0.025, lams=BET_LAMS):
    return bounded_mean_log_evalue(d, bound, mu0, lams) >= np.log(1 / alpha)


def bounded_mean_evalue(d, lams=BET_LAMS, bound=1.0):
    """E-value against H0: E[d] >= 0 (kept for the earlier simulation columns); see bounded_mean_log_evalue."""
    return np.exp(bounded_mean_log_evalue(d, bound, 0.0, lams))


def bounded_mean_upper_bound(d, bound, alpha=0.025, lams=BET_LAMS, tol=1e-7):
    """One-sided (1 - alpha) upper confidence bound for E[d] by inverting the e-test: the smallest mu0 whose null
    E[d] >= mu0 is rejected. The e-value is non-decreasing in mu0, so the rejected set is [U, bound); hence
    'reject H0: E[d] >= m'  <=>  U < m (up to the bisection tolerance): the interval agrees with the test."""
    lo, hi = -bound * (1 - 1e-9), bound * (1 - 1e-9)
    if not bounded_mean_reject(d, bound, hi, alpha, lams):
        return float(bound)
    if bounded_mean_reject(d, bound, lo, alpha, lams):
        return float(-bound)
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if bounded_mean_reject(d, bound, mid, alpha, lams):
            hi = mid
        else:
            lo = mid
    return float(hi)


def holm(ps):
    ps = np.asarray(ps, float)
    order, adj, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i])
        adj[i] = min(1.0, run)
    return adj


# ------------------------------------------------------------------ analytical sample size
def n_one_sided(delta, sigma, alpha=0.025, power=0.9, t_correct=True):
    """Smallest n with power >= target for a one-sided one-sample test of mean delta (> 0), SD sigma."""
    if delta <= 0 or sigma <= 0:
        return np.inf
    n = ((stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)) * sigma / delta) ** 2
    if not t_correct:
        return int(np.ceil(n))
    n = max(int(np.ceil(n)), 3)
    while power_t(delta, sigma, n, alpha) < power:
        n += 1
    while n > 3 and power_t(delta, sigma, n - 1, alpha) >= power:
        n -= 1
    return n


def power_t(delta, sigma, n, alpha=0.025):
    """Power of the one-sided paired t test (noncentral t)."""
    df = n - 1
    nc = delta / sigma * np.sqrt(n)
    return float(stats.nct.sf(stats.t.ppf(1 - alpha, df), df, nc))


def power_z(delta, sigma, n, alpha=0.025):
    return float(stats.norm.sf(stats.norm.ppf(1 - alpha) - delta / sigma * np.sqrt(n)))


def power_joint(dC, sC, dE, sE, rho, n, alpha=0.025, alpha_E=None):
    """IUT power: P(Z_C > z_aC and Z_E > z_aE) with Z ~ bivariate normal, means delta/sigma*sqrt(n), correlation rho.
    alpha applies to the collision component; alpha_E (default = alpha) to the path component."""
    alpha_E = alpha if alpha_E is None else alpha_E
    zc, ze = stats.norm.ppf(1 - alpha), stats.norm.ppf(1 - alpha_E)
    mu = np.array([dC / sC * np.sqrt(n), dE / sE * np.sqrt(n)])
    cov = np.array([[1.0, rho], [rho, 1.0]])
    # P(Z1 > zc, Z2 > ze) = P(-Z1 < -zc, -Z2 < -ze)
    return float(stats.multivariate_normal(mean=-mu, cov=cov).cdf(np.array([-zc, -ze])))


def n_joint(dC, sC, dE, sE, rho, alpha=0.025, power=0.9, nmax=200000, alpha_E=None):
    lo, hi = 2, 2
    while power_joint(dC, sC, dE, sE, rho, hi, alpha, alpha_E) < power:
        hi *= 2
        if hi > nmax:
            return np.inf
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if power_joint(dC, sC, dE, sE, rho, mid, alpha, alpha_E) >= power:
            hi = mid
        else:
            lo = mid
    return hi


# ------------------------------------------------------------------ exponential tilting
def tilt_weights(T, target):
    """Weights w_i ∝ exp(theta·T_i) on rows of T (n x k) with sum_i w_i T_i = target (minimum KL from uniform).
    Raises ValueError if the target is not reached (outside the convex hull)."""
    T = np.asarray(T, float)
    target = np.asarray(target, float)
    if np.any(target < T.min(0)) or np.any(target > T.max(0)):
        raise ValueError("tilting target outside the range of the observed values")
    scale = T.std(0) + 1e-12
    Ts, ts = (T - T.mean(0)) / scale, (target - T.mean(0)) / scale

    def f(th):
        a = Ts @ th
        amax = a.max()
        w = np.exp(a - amax)
        Z = w.sum()
        val = amax + np.log(Z) - th @ ts
        grad = (w @ Ts) / Z - ts
        return val, grad

    res = optimize.minimize(f, np.zeros(T.shape[1]), jac=True, method="BFGS", options={"gtol": 1e-10, "maxiter": 5000})
    a = Ts @ res.x
    w = np.exp(a - a.max())
    w /= w.sum()
    err = np.abs(w @ T - target).max()
    if not np.isfinite(err) or err > 1e-6 * max(1.0, np.abs(target).max()):
        raise ValueError(f"tilting target not reached (max error {err:.2e})")
    return w


def tilt_moments(dC, dE, mC, mE, vC=None, vE=None):
    """Tilted weights so that E_w[dC]=mC, E_w[dE]=mE and, if given, Var_w[dC]=vC, Var_w[dE]=vE."""
    cols, tgt = [dC, dE], [mC, mE]
    if vC is not None:
        cols.append(dC ** 2)
        tgt.append(vC + mC ** 2)
    if vE is not None:
        cols.append(dE ** 2)
        tgt.append(vE + mE ** 2)
    return tilt_weights(np.column_stack(cols), tgt)


# ---------------------------------------------------------------- graphical multiplicity procedure (revised design)
def graph_procedure(log_e, weights, transitions, alpha):
    """Graphical sequentially rejective procedure (Bretz, Maurer, Brannath, Posch 2009, Algorithm 1) applied to
    e-value based p-values p_j = min(1, 1/E_j), which are valid p-values (Markov). Strong FWER <= alpha for any
    dependence between the p-values, because the procedure is a shortcut of a closed test with weighted Bonferroni
    intersection tests.
    log_e: {name: log e-value}; weights: {name: initial weight} (sum <= 1); transitions: {name: {name2: g}} with row
    sums <= 1 and no self-loops. Returns (rejected set, level of every hypothesis: the local level at which it was
    rejected, or the local level finally available to it if not rejected)."""
    names = list(log_e)
    w = {h: float(weights.get(h, 0.0)) for h in names}
    g = {h: {k: float(transitions.get(h, {}).get(k, 0.0)) for k in names if k != h} for h in names}
    if sum(w.values()) > 1 + 1e-12 or any(sum(r.values()) > 1 + 1e-12 for r in g.values()):
        raise ValueError("weights or transition rows sum to more than 1")
    active, rejected, at = set(names), set(), {}
    while True:
        cand = [h for h in active if w[h] > 0 and log_e[h] >= np.log(1.0 / (w[h] * alpha))]
        if not cand:
            break
        j = sorted(cand, key=names.index)[0]          # any order gives the same final result (Bretz et al.)
        active.discard(j)
        rejected.add(j)
        at[j] = w[j] * alpha
        for l in active:
            w[l] += w[j] * g[j].get(l, 0.0)
        new = {}
        for l in active:
            new[l] = {}
            for k in active:
                if k == l:
                    continue
                den = 1.0 - g[l].get(j, 0.0) * g[j].get(l, 0.0)
                new[l][k] = (g[l].get(k, 0.0) + g[l].get(j, 0.0) * g[j].get(k, 0.0)) / den if den > 1e-15 else 0.0
        g = {l: new[l] for l in active}
        w[j] = 0.0
    return rejected, {h: (at[h] if h in rejected else w[h] * alpha) for h in names}

# Guidance of every arm on the same unguided states, and the strength factor alpha_s of the uniform arm.
#   python -m experiments.U1_ablation.gradients          -> results/U1_ablation/gradients.csv
import numpy as np
import pandas as pd

from experiments.U1_ablation.common import OUT, THRESHOLD, cell_values, cells, eligible, seed_of, segment, strata
from guidance.method_2_pixel_uncertainty.log_survival import log_survival_grad
from trajectory_planner import guidance as seg
from trajectory_planner import trajectory as tr
from trajectory_planner.diffusion import T_MIN, beta
from trajectory_planner.prior import make_prior, sample_prior
from trajectory_planner.score import score, tweedie, tweedie_vjp

STEPS, N, AT = 500, 16, [50, 100, 150, 200]      # t = 0.9, 0.8, 0.7, 0.6
prior = make_prior()
paths = tr.from_interior(sample_prior(prior, 2000, np.random.default_rng(7))[0])
dt = (1 - T_MIN) / STEPS


def unguided(seed):
    rng = np.random.default_rng(seed)
    x, out = rng.standard_normal((N, prior.means.shape[1])), []
    for i in range(max(AT) + 1):
        t = 1 - i * dt
        if i in AT:
            out.append((t, x.copy()))
        b = beta(t)
        x = x + (0.5 * b * x + b * score(x, t, prior)) * dt + np.sqrt(b * dt) * rng.standard_normal(x.shape)
    return out


def term(states, c, v):
    # J^T g at every state, stacked
    if len(c) == 0:
        return np.zeros((len(states), N, prior.means.shape[1]))
    return np.stack([tweedie_vjp(x, t, prior, tr.to_interior(log_survival_grad(tr.from_interior(tweedie(x, t, prior)), c, v))) for t, x in states])


def main():
    rows = []
    for sid in eligible:
        hit = seg.min_clearance(paths, *segment(sid)) < seg.ROBOT_RADIUS
        left = paths[:, tr.H // 2, 0] < 0
        c, p, log1mp = cells(sid)
        states = unguided(seed_of(sid))
        low = p < THRESHOLD
        binary, prob = cell_values("binary", p, log1mp), log1mp
        bl, bh = term(states, c[low], binary[low]), term(states, c[~low], binary[~low])
        pl, ph = term(states, c[low], prob[low]), term(states, c[~low], prob[~low])
        g = {"binary": bl + bh, "low_muted": pl + bh, "probabilistic": pl + ph, "high_muted": bl + ph}
        norm = {k: np.sqrt((v**2).sum(-1).mean()) for k, v in g.items()}
        alpha = norm["low_muted"] / norm["binary"] if norm["binary"] > 1e-6 else 1.0
        g["uniform"], norm["uniform"] = alpha * g["binary"], alpha * norm["binary"]
        row = {"scene": sid, "stratum": strata[sid], "n_cells": len(p), "n_low": int(low.sum()), "alpha": alpha,
               "hit_left": hit[left].mean(), "hit_right": hit[~left].mean()}
        for k, v in g.items():
            row[f"norm_{k}"] = norm[k]
            row[f"push_{k}"] = v.reshape(len(states), N, -1, 2)[..., 0].sum(-1).mean()
            for ref in ["binary", "probabilistic"]:
                d = np.linalg.norm(v) * np.linalg.norm(g[ref])
                row[f"cos_{k}_{ref}"] = (v * g[ref]).sum() / d if d > 1e-12 else np.nan
        rows.append(row)
    OUT.mkdir(exist_ok=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "gradients.csv", index=False)
    print(d[["alpha", "n_cells", "n_low"]].describe().round(3))


if __name__ == "__main__":
    main()

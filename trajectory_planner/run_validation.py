"""Numerical validation and figures for the trajectory planner.

From the AI360 repository root:   python -m trajectory_planner.run_validation

Writes
  results/figures/trajectory_planner/*.png
  results/summaries/trajectory_planner_validation.json
All randomness uses fixed seeds, so reruns give identical numbers on the same machine.
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import guidance as gd
from . import show_results
from . import trajectory as tr
from .diffusion import forward_sample
from .prior import make_prior, sample_prior
from .sampler import sample_trajectories
from .score import log_prob, responsibilities, score

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures" / "trajectory_planner"
SUMMARY = ROOT / "results" / "summaries" / "trajectory_planner_validation.json"

N_SAMPLES = 2000
N_STEPS = 500
LAMBDAS = [0.0, 0.1, 0.3, 1.0, 3.0, 10.0]


def draw_obstacle(ax):
    ax.plot([gd.SEG_A[0], gd.SEG_B[0]], [gd.SEG_A[1], gd.SEG_B[1]], color="k", lw=4,
            solid_capstyle="butt", label="obstacle")


def setup_axes(ax, title):
    ax.plot(*tr.START, "go", ms=8)
    ax.plot(*tr.GOAL, "r*", ms=12)
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-1.8, 2.8)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title, fontsize=10)


def mode_of(tau, prior):
    return responsibilities(tr.to_interior(tau), 1e-6, prior).argmax(1)


def lateral_std_profile(tau, modes, prior):
    """Std of the lateral deviation from the assigned template, per waypoint."""
    mus = tr.from_interior(prior.means)
    resid = (tau - mus[modes]) @ tr.lateral_direction()
    return resid.std(0)


def binom_ci(p, n):
    half = 1.96 * np.sqrt(max(p * (1 - p), 1e-12) / n)
    return [max(0.0, p - half), min(1.0, p + half)]


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    prior = make_prior()
    M = len(prior.weights)
    out = {"config": {"H": tr.H, "start": tr.START.tolist(), "goal": tr.GOAL.tolist(),
                      "offsets": tr.OFFSETS.tolist(), "n_samples": N_SAMPLES, "n_steps": N_STEPS,
                      "obstacle": [gd.SEG_A.tolist(), gd.SEG_B.tolist()],
                      "robot_radius": gd.ROBOT_RADIUS, "r_safe": gd.R_SAFE, "eps": gd.EPS}}

    # 1. score vs finite differences
    rng = np.random.default_rng(0)
    z0, _ = sample_prior(prior, 4, rng)
    fd_err = {}
    for t in [0.005, 0.05, 0.3, 0.7, 1.0]:
        x, _ = forward_sample(z0, t, rng)
        s = score(x, t, prior)
        D = x.shape[1]
        fd = np.stack([(log_prob(x + 1e-5 * e, t, prior) - log_prob(x - 1e-5 * e, t, prior)) / 2e-5
                       for e in np.eye(D)], 1)
        fd_err[str(t)] = float(np.abs(s - fd).max() / np.abs(fd).max())
    out["score_fd_max_rel_error"] = fd_err

    # 2. unguided reverse diffusion vs exact prior samples
    z_exact, lab_exact = sample_prior(prior, N_SAMPLES, np.random.default_rng(1))
    tau_exact = tr.from_interior(z_exact)
    t0 = time.time()
    tau_em = sample_trajectories(prior, N_SAMPLES, N_STEPS, seed=2)
    em_time = time.time() - t0
    m_em, m_ex = mode_of(tau_em, prior), mode_of(tau_exact, prior)
    f_em = np.bincount(m_em, minlength=M) / N_SAMPLES
    f_ex = np.bincount(m_ex, minlength=M) / N_SAMPLES
    std_em = lateral_std_profile(tau_em, m_em, prior)
    std_ex = lateral_std_profile(tau_exact, m_ex, prior)
    std_true = np.sqrt(np.concatenate([[0], np.diag(prior.cov)[0::2], [0]]))
    mid = slice(tr.H // 4, 3 * tr.H // 4)
    out["unguided_recovery"] = {
        "mode_freq_em": f_em.tolist(),
        "mode_freq_exact_samples": f_ex.tolist(),
        "mode_freq_prior": prior.weights.tolist(),
        "tv_em_vs_prior": float(0.5 * np.abs(f_em - prior.weights).sum()),
        "tv_exact_samples_vs_prior": float(0.5 * np.abs(f_ex - prior.weights).sum()),
        "lateral_std_ratio_em_over_true_middle_half": float(np.mean(std_em[mid] / std_true[mid])),
        "lateral_std_ratio_exact_over_true_middle_half": float(np.mean(std_ex[mid] / std_true[mid])),
        "collision_rate_em": float(gd.collides(tau_em).mean()),
        "collision_rate_exact_samples": float(gd.collides(tau_exact).mean()),
        "wall_time_s": em_time,
    }

    # 3. guidance sweep
    sweep, samples = [], {}
    for lam in LAMBDAS:
        t0 = time.time()
        tau = sample_trajectories(prior, N_SAMPLES, N_STEPS, seed=3, lam=lam)
        dt = time.time() - t0
        coll = gd.collides(tau)
        clear = gd.min_clearance(tau)
        samples[lam] = tau
        sweep.append({"lambda": lam, "use_jacobian": True,
                      "collision_rate": float(coll.mean()),
                      "collision_rate_95ci": binom_ci(coll.mean(), N_SAMPLES),
                      "mean_path_length": float(tr.path_length(tau).mean()),
                      "median_clearance": float(np.median(clear)),
                      "mode_freq": (np.bincount(mode_of(tau, prior), minlength=M) / N_SAMPLES).tolist(),
                      "all_finite": bool(np.isfinite(tau).all()),
                      "wall_time_s": dt})
    tau_nj = sample_trajectories(prior, N_SAMPLES, N_STEPS, seed=3, lam=1.0, use_jacobian=False)
    sweep.append({"lambda": 1.0, "use_jacobian": False,
                  "collision_rate": float(gd.collides(tau_nj).mean()),
                  "mean_path_length": float(tr.path_length(tau_nj).mean()),
                  "median_clearance": float(np.median(gd.min_clearance(tau_nj)))})
    out["guidance_sweep"] = sweep

    # 4. endpoints and reproducibility
    all_tau = [tau_em, tau_nj] + list(samples.values())
    out["endpoint_max_abs_error"] = float(max(
        max(np.abs(t[:, 0] - tr.START).max(), np.abs(t[:, -1] - tr.GOAL).max()) for t in all_tau))
    again = sample_trajectories(prior, N_SAMPLES, N_STEPS, seed=3, lam=1.0)
    out["reproducible_same_seed"] = bool(np.array_equal(again, samples[1.0]))

    with open(SUMMARY, "w") as f:
        json.dump(out, f, indent=2)

    # ---- figures ----
    colors = plt.cm.viridis(np.linspace(0, 0.9, M))
    mus = tr.templates()

    fig, ax = plt.subplots(figsize=(5, 5.5))
    for k in range(M):
        idx = np.where(lab_exact == k)[0][:40]
        ax.plot(tau_exact[idx, :, 0].T, tau_exact[idx, :, 1].T, color=colors[k], alpha=0.2, lw=0.8)
        ax.plot(mus[k, :, 0], mus[k, :, 1], color=colors[k], lw=2.5, label=f"offset {tr.OFFSETS[k]:+.1f}")
    draw_obstacle(ax)
    setup_axes(ax, "Templates and exact prior samples")
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_prior_templates.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    for ax, tau, title in [(axes[0], tau_exact, "Exact prior samples"),
                           (axes[1], tau_em, f"Unguided reverse EM ({N_STEPS} steps)")]:
        ax.plot(tau[:200, :, 0].T, tau[:200, :, 1].T, color="C0", alpha=0.15, lw=0.8)
        draw_obstacle(ax)
        setup_axes(ax, title)
    w = 0.38
    axes[2].bar(np.arange(M) - w / 2, f_ex, w, label="exact samples")
    axes[2].bar(np.arange(M) + w / 2, f_em, w, label="reverse EM")
    axes[2].axhline(1 / M, color="k", ls=":", label=r"prior $\pi_m$")
    axes[2].set_xticks(range(M), [f"{o:+.1f}" for o in tr.OFFSETS])
    axes[2].set_xlabel("template offset (m)")
    axes[2].set_title("Mode frequencies", fontsize=10)
    axes[2].legend(fontsize=8)
    s = tr.path_parameter()
    axes[3].plot(s, std_true, "k-", label=r"$\sqrt{\Sigma_{hh}}$ (true)")
    axes[3].plot(s, std_ex, "C0--", label="exact samples")
    axes[3].plot(s, std_em, "C1:", lw=2, label="reverse EM")
    axes[3].set_xlabel("path parameter s")
    axes[3].set_ylabel("lateral std (m)")
    axes[3].set_title("Within-mode lateral spread", fontsize=10)
    axes[3].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_unguided_recovery.png", dpi=150)
    plt.close(fig)

    show = [0.0, 0.3, 1.0, 3.0]
    fig, axes = plt.subplots(1, len(show), figsize=(4.5 * len(show), 5))
    for ax, lam in zip(axes, show):
        tau = samples[lam][:200]
        hit = gd.collides(tau)
        ax.plot(tau[~hit, :, 0].T, tau[~hit, :, 1].T, color="C0", alpha=0.15, lw=0.8)
        ax.plot(tau[hit, :, 0].T, tau[hit, :, 1].T, color="C3", alpha=0.4, lw=0.8)
        draw_obstacle(ax)
        rate = [r for r in sweep if r["lambda"] == lam and r["use_jacobian"]][0]["collision_rate"]
        setup_axes(ax, rf"$\lambda$ = {lam}: collision rate {rate:.3f}")
    fig.suptitle("Guided reverse EM (red = collides with the known obstacle)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_guided_samples.png", dpi=150)
    plt.close(fig)

    jac = [r for r in sweep if r["use_jacobian"]]
    lam_plot = [max(r["lambda"], 0.03) for r in jac]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].errorbar(lam_plot, [r["collision_rate"] for r in jac],
                     yerr=np.abs(np.array([r["collision_rate_95ci"] for r in jac]).T
                                 - [r["collision_rate"] for r in jac]), marker="o", capsize=3)
    axes[0].set_xscale("log")
    axes[0].set_xlabel(r"guidance scale $\lambda$ ($\lambda$=0 drawn at 0.03)")
    axes[0].set_ylabel("collision rate")
    axes[1].plot(lam_plot, [r["mean_path_length"] for r in jac], marker="o")
    axes[1].axhline(np.linalg.norm(tr.GOAL - tr.START), color="k", ls=":", label="straight line")
    axes[1].set_xscale("log")
    axes[1].set_xlabel(r"guidance scale $\lambda$")
    axes[1].set_ylabel("mean path length (m)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_guidance_sweep.png", dpi=150)
    plt.close(fig)

    print(f"wrote {SUMMARY.relative_to(ROOT)} and {FIG_DIR.relative_to(ROOT)}/")
    show_results.main()


if __name__ == "__main__":
    main()

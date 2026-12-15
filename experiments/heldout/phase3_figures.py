# Phase 3 figures (reads the Phase 3 CSVs only).
#   python -m experiments.heldout.phase3_figures -> results/heldout/phase3_power_design/figures/*.png
# Palette: dataviz reference palette (categorical slots 1-4; blue sequential ramp steps 250-700 for ordered effects).
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

P3 = Path("results/heldout/phase3_power_design")
FIG = P3 / "figures"
FIG.mkdir(parents=True, exist_ok=True)
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
SEQ = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "legend.frameon": False, "axes.titlelocation": "left",
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2})

pw = pd.read_csv(P3 / "power_results.csv")
ss = pd.read_csv(P3 / "sample_sizes.csv")
cb = pd.read_csv(P3 / "compute_budget.csv")


def sim(h, scen, test):
    d = pw[(pw.hypothesis == h) & (pw.scenario == scen) & (pw.test == test)].sort_values("n")
    return d.n.to_numpy(), d.rate.to_numpy(), d.mcse.to_numpy()


# 1. power curves, H1 primary (collision superiority + path NI 5 cm), tilted alternatives
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, r in zip(axes, [1, 1.5]):
    for col, dpp in zip(SEQ, [0.5, 0.75, 1.0, 1.5, 1.77]):
        n, p, se = sim("H1", f"dC={dpp}pp dE=0.0cm r={r:g}", "PRIMARY")
        ax.fill_between(n, p - 2 * se, p + 2 * se, color=col, alpha=0.18, lw=0)
        ax.plot(n, p, color=col, label=f"{dpp:g} pp" + (" (exploratory est.)" if dpp == 1.77 else ""))
    ax.axhline(0.9, color=INK2, lw=0.8, ls=":")
    ax.set_xlabel("independent eligible mirror scenes")
    ax.set_title(f"variance {'as observed' if r == 1 else 'x1.5 (new population)'}")
axes[0].set_ylabel("power (simulated, ±2 MC s.e.)")
axes[1].legend(title="true collision reduction", loc="upper left", bbox_to_anchor=(1.02, 1.0))
fig.suptitle("H1 primary: M2A@0.5 vs B3A@0.5, noise 0.05, λ=1 — collision superiority (exact e-test, one-sided 0.025) AND path non-inferiority 5 cm "
             "(paired t, one-sided 0.005); true path difference 0.\nWith path cost <= 3 cm the exact path rule (e-test, clipped at 5 m) gives the same power within MC error (power_final.csv).", fontsize=8, x=0.0, ha="left")
fig.tight_layout()
fig.savefig(FIG / "power_curves_H1.png")
plt.close(fig)

# 2. sample-size sensitivity (90% power, fixed-sequence alpha) vs collision effect
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
scen = [("observed", CAT[0]), ("bootstrap 97.5% upper", CAT[1]), ("variance x1.5", CAT[2])]
for ax, h, title in zip(axes, ["H1", "H2", "H3"], ["H1 (M2A vs B3A)", "H2 (M2D vs B3D)", "H3 interaction"]):
    for sn, col in scen:
        d = ss[(ss.hypothesis == h) & (ss.endpoint == "collision superiority") & (ss.power == 0.9) &
               (ss.alpha == 0.025) & (ss.sigma_scenario == sn)]
        ax.plot(d.delta_C_pp, d.n_required, "o-", color=col, ms=4, label=sn)
    ax.set_yscale("log")
    ax.set_xlabel("collision effect (pp)")
    ax.set_title(title)
axes[0].set_ylabel("required scenes (90% power)")
axes[0].legend(title="SD of scene difference", loc="upper right")
fig.suptitle("Analytical sample size, one-sided α=0.025, normal/t approximation with E[d²] held fixed (understates the exact e-test's need)", fontsize=8, x=0.0, ha="left")
fig.tight_layout()
fig.savefig(FIG / "sample_size_sensitivity.png")
plt.close(fig)

# 3. joint power vs marginal powers, H1 at dC=1pp, dE=2cm (superiority) - shows why marginals are not multiplied
fig, ax = plt.subplots(figsize=(4.6, 3.0))
s = "dC=1.0pp dE=2.0cm r=1"
nC, pC, _ = sim("H1", s, "C_evalue")
nE, pE, _ = sim("H1", s, "E_sup_t_a005")
nJ, pJ, seJ = sim("H1", s, "JOINT_SUP")
ax.plot(nC, pC, color=CAT[0], label="collision alone (exact e-test)")
ax.plot(nE, pE, color=CAT[1], label="path superiority alone (paired t, 0.005)")
ax.plot(nJ, pJ, color=CAT[2], label="joint IUT (simulated)")
ax.plot(nJ, pC * pE, color=CAT[3], ls="--", label="product of marginals (assumes independence)")
ax.axhline(0.9, color=INK2, lw=0.8, ls=":")
ax.set_xlabel("independent eligible mirror scenes")
ax.set_ylabel("power")
ax.legend(loc="lower right")
ax.set_title("H1 joint superiority at 1 pp and 2 cm (variance as observed)")
fig.tight_layout()
fig.savefig(FIG / "joint_power_H1.png")
plt.close(fig)

# 4. compute trade-off: H1 primary power at 1 pp vs planning CPU-hours (4-method design), per n
fig, ax = plt.subplots(figsize=(4.6, 3.0))
per_scene_h = cb.loc[cb.design.str.startswith("2 recommended"), "planning_cpu_h_central"].iloc[0] / \
    cb.loc[cb.design.str.startswith("2 recommended"), "eligible_mirror_scenes"].iloc[0]
per_scene_h1 = cb.loc[cb.design.str.startswith("1 minimal"), "planning_cpu_h_central"].iloc[0] / \
    cb.loc[cb.design.str.startswith("1 minimal"), "eligible_mirror_scenes"].iloc[0]
for r, ls in [(1, "-"), (1.5, "--")]:
    n, p, _ = sim("H1", f"dC=1.0pp dE=0.0cm r={r:g}", "PRIMARY")
    ax.plot(n * per_scene_h, p, ls, color=CAT[0], label=f"4 methods (H1-H3), variance x{r:g}")
    ax.plot(n * per_scene_h1, p, ls, color=CAT[1], label=f"2 methods (H1 only), variance x{r:g}")
ax.axhline(0.9, color=INK2, lw=0.8, ls=":")
ax.set_xlabel("planning CPU-hours (central estimate, measured per-scene cost)")
ax.set_ylabel("H1 primary power at 1 pp")
ax.legend(loc="lower right", fontsize=7)
ax.set_title("Power vs computation (H1 primary, 1 pp, path NI 5 cm)")
fig.tight_layout()
fig.savefig(FIG / "compute_tradeoff.png")
plt.close(fig)

# 5. sparsity and influence of the observed per-scene collision differences (noise 0.05, lambda 1)
z = np.load(P3 / "per_scene_contrasts.npz")
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
for ax, h, sign, title in zip(axes, ["H1", "H2", "H3"], [1, 1, 1], ["H1: M2A − B3A", "H2: M2D − B3D", "H3: interaction I"]):
    k = np.rint(16 * z[f"{h}__noise_0.05__C"]).astype(int)
    u, c = np.unique(k[k != 0], return_counts=True)
    ax.bar(u, c, width=0.8, color=CAT[0])
    ax.set_title(f"{title}: {np.sum(k != 0)} of {len(k)} scenes non-tied")
    ax.set_xlabel("per-scene difference (collisions of 16)")
axes[0].set_ylabel("scenes")
fig.suptitle("Observed (not simulated) per-scene collision differences, noise 0.05, λ=1; tied scenes (0) omitted",
             fontsize=8, x=0.0, ha="left")
fig.tight_layout()
fig.savefig(FIG / "sparsity_collision_differences.png")
plt.close(fig)
print("figures written to", FIG)


# 6. final rules: power vs true path cost, H1 at 1 pp, margin 5 cm, n = 3000 / 4000 (power_final.csv)
pf = pd.read_csv(P3 / "power_final.csv")
fig, axes = plt.subplots(1, 3, figsize=(10, 3.0), sharey=True)
styles = {"PRIMARY_NI5_e5": (CAT[0], "exact e-test, clipped at 5 m (recommended)"),
          "PRIMARY_NI5_e8": (CAT[2], "exact e-test, clipped at 8 m"),
          "PRIMARY_NI5_t005": (CAT[1], "paired t at 0.005 (asymptotic only)")}
for ax, r in zip(axes, [1.0, 1.5, 1.94]):
    for test, (col, lab) in styles.items():
        for n, ls in [(4000, "-"), (3000, "--")]:
            d = pf[(pf.hypothesis == "H1") & (pf.delta_C_pp == 1.0) & (pf.r == r) & (pf.n == n) & (pf.test == test)]
            d = d.sort_values("path_cost_cm")
            ax.plot(d.path_cost_cm, d.rate, ls, color=col, marker="o", ms=4, label=f"{lab}, n={n}")
    ax.axhline(0.9, color=INK2, lw=0.8, ls=":")
    ax.set_xlabel("true path cost (cm); NI margin 5 cm")
    ax.set_title(f"variance x{r:g}" + (" (bootstrap upper SD)" if r == 1.94 else ""))
axes[0].set_ylabel("power, H1 primary at 1 pp (simulated)")
axes[2].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
fig.suptitle("H1 primary (collision e-test AND path non-inferiority): dependence on the true path cost and the path rule",
             fontsize=8, x=0.0, ha="left")
fig.savefig(FIG / "power_vs_path_cost_final.png")
plt.close(fig)

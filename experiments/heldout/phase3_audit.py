# Phase 3, part 1: read-only re-audit of the Phase 2 statistics (results/heldout/exploratory_phase2/).
#   python -m experiments.heldout.phase3_audit   -> results/heldout/phase3_power_design/audit_phase2.{json,md}
# Reproduces the 24 Phase 2 differences and Monte Carlo sign-flip p-values exactly (same seed), then recomputes
# them without Monte Carlo error (exact convolution for collision, 10^6 draws for path), adds paired-t p-values,
# Monte Carlo standard errors, Holm/IUT decisions under each, and baseline-fairness contrasts. Writes nothing in
# Phase 1 or Phase 2 folders.
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from experiments.heldout import phase3_lib as L

P2 = Path("results/heldout/exploratory_phase2")
P3 = Path("results/heldout/phase3_power_design")
P3.mkdir(parents=True, exist_ok=True)
B, SEED_FLIP = 10000, 20261213
PAIRS = [("M2A@0.5", "B3A@0.5"), ("M2D@0.05", "B3D@0.05"), ("M2D@0.05", "M2A@0.5"), ("B3D@0.05", "B3A@0.5")]

data = L.load_data()
x = L.scene_means(data)
ne = data["nf"] + data["nr"]
signs = np.random.default_rng(SEED_FLIP).choice([-1.0, 1.0], size=(B, ne))
big_rng = np.random.default_rng(20261215)


def mc_big(d, n_draw=1_000_000, chunk=50_000):
    """Near-exact sign-flip p-values (one-sided less, two-sided) with 10^6 draws."""
    t, le, ab = d.sum(), 0, 0
    for _ in range(n_draw // chunk):
        s = big_rng.choice([-1.0, 1.0], size=(chunk, len(d))) @ d
        le += np.sum(s <= t + 1e-12)
        ab += np.sum(np.abs(s) >= abs(t) - 1e-12)
    return (1 + le) / (n_draw + 1), (1 + ab) / (n_draw + 1)


fam_old = pd.read_csv(P2 / "family.csv")
rows = []
for A, Bm in PAIRS:
    for c in L.CONDS:
        for ep in ["C", "E"]:
            key = "C" if ep == "C" else "P"
            d = x[(c, A, 1, key)] - x[(c, Bm, 1, key)]
            p2_mc, p1_mc = L.signflip_mc_p(d, signs, "two-sided"), L.signflip_mc_p(d, signs, "less")
            if ep == "C":
                k = np.rint(d * L.K_TRAJ).astype(int)
                assert np.allclose(k / L.K_TRAJ, d)
                p2_x, p1_x, method = L.signflip_exact_p(k, "two-sided"), L.signflip_exact_p(k, "less"), "exact"
            else:
                p1_x, p2_x = mc_big(d)
                method = "MC 1e6"
            n = len(d)
            tstat = d.mean() / (d.std(ddof=1) / np.sqrt(n))
            old = fam_old[(fam_old.A == A) & (fam_old.B == Bm) & (fam_old.condition == c) & (fam_old.ep == ep)].iloc[0]
            rows.append({"A": A, "B": Bm, "condition": c, "ep": ep, "diff": d.mean(), "sd": d.std(ddof=1),
                         "p2_phase2": old.p_signflip, "p2_mc_repro": p2_mc, "p1_phase2": old.p_one_sided_A_lower,
                         "p1_mc_repro": p1_mc, "mcse_p2": np.sqrt(p2_mc * (1 - p2_mc) / B),
                         "p2_exact": p2_x, "p1_exact": p1_x, "exact_method": method,
                         "p2_t": 2 * stats.t.sf(abs(tstat), n - 1), "p1_t": stats.t.cdf(tstat, n - 1)})
df = pd.DataFrame(rows)
repro = float(np.max(np.abs(df.p2_phase2 - df.p2_mc_repro)) + np.max(np.abs(df.p1_phase2 - df.p1_mc_repro)))
diff_repro = float(np.max(np.abs(df["diff"].to_numpy() - fam_old["diff"].to_numpy())))
assert repro < 1e-12 and diff_repro < 1e-12, (repro, diff_repro)
for col in ["p2_phase2", "p2_exact", "p2_t"]:
    df["holm_" + col] = L.holm(df[col])

# probability that a fresh 10,000-draw Monte Carlo would flip each Holm decision at 0.05 (resampling the MC p-values)
rng = np.random.default_rng(20261216)
flip = np.zeros(len(df))
base = df.holm_p2_exact.to_numpy() <= 0.05
for _ in range(2000):
    pm = (1 + rng.binomial(B, df.p2_exact.to_numpy())) / (B + 1)
    flip += (L.holm(pm) <= 0.05) != base
df["holm_decision_flip_prob_MC10k"] = flip / 2000

# IUT (pairs 1 and 2) under each p-value version, Holm over 6
iut = []
for A, Bm in PAIRS[:2]:
    for c in L.CONDS:
        rc = df[(df.A == A) & (df.condition == c) & (df.ep == "C")].iloc[0]
        re = df[(df.A == A) & (df.condition == c) & (df.ep == "E")].iloc[0]
        iut.append({"A": A, "B": Bm, "condition": c, "p_IUT_phase2": max(rc.p1_phase2, re.p1_phase2),
                    "p_IUT_exact": max(rc.p1_exact, re.p1_exact), "p_IUT_t": max(rc.p1_t, re.p1_t)})
iut = pd.DataFrame(iut)
for col in ["p_IUT_phase2", "p_IUT_exact", "p_IUT_t"]:
    iut["holm_" + col] = L.holm(iut[col])

# baseline fairness: H1 at matched lambda 0.5 / 1 / 2, and against the validation-selected binary lambda (0.5 on noise)
frozen = json.loads(Path("results/heldout_freeze/frozen.json").read_text())
fair = []
for c in L.CONDS:
    for la, lb in [(0.5, 0.5), (1, 1), (2, 2), (frozen["selected_lambda"][c]["M2A@0.5"], frozen["selected_lambda"][c]["B3A@0.5"])]:
        for A, Bm in PAIRS[:2]:
            dC = x[(c, A, la, "C")] - x[(c, Bm, lb, "C")]
            dE = x[(c, A, la, "P")] - x[(c, Bm, lb, "P")]
            fair.append({"condition": c, "A": A, "lamA": la, "B": Bm, "lamB": lb, "dC_pp": 100 * dC.mean(),
                         "dE_cm": 100 * dE.mean(), "scenes_A_better_C": int((dC < 0).sum()), "scenes_B_better_C": int((dC > 0).sum()),
                         "p1_exact_C": L.signflip_exact_p(np.rint(16 * dC).astype(int), "less"),
                         "z_signflip_E": float(L.signflip_z(dE))})
fair = pd.DataFrame(fair).drop_duplicates(subset=["condition", "A", "lamA", "B", "lamB"])

df.to_csv(P3 / "audit_phase2_family.csv", index=False)
iut.to_csv(P3 / "audit_phase2_iut.csv", index=False)
fair.to_csv(P3 / "audit_phase2_fairness.csv", index=False)
out = {"reproduction": {"max_abs_diff_p_mc": repro, "max_abs_diff_estimates": diff_repro},
       "holm_rejections_0.05": {c: int((df["holm_" + c] <= 0.05).sum()) for c in ["p2_phase2", "p2_exact", "p2_t"]},
       "iut_holm_rejections_0.05": {c: int((iut["holm_" + c] <= 0.05).sum()) for c in ["p_IUT_phase2", "p_IUT_exact", "p_IUT_t"]}}
(P3 / "audit_phase2.json").write_text(json.dumps(out, indent=1))
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(json.dumps(out, indent=1))
print(df[["A", "condition", "ep", "diff", "p2_phase2", "mcse_p2", "p2_exact", "p2_t", "holm_p2_phase2", "holm_p2_exact",
          "holm_p2_t", "holm_decision_flip_prob_MC10k"]].round(4).to_string())
print(iut.round(4).to_string())
print(fair.round(4).to_string())

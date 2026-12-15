# Phase 3, part 2: per-scene descriptives that feed the power analysis (read-only on the held-out runs).
#   python -m experiments.heldout.phase3_descriptives -> results/heldout/phase3_power_design/descriptives.{csv,json}
# Contrasts (A - B, negative = A better): H1 M2A@0.5 - B3A@0.5; H2 M2D@0.05 - B3D@0.05;
# H3 interaction I = (B3D - B3A) - (M2D - M2A) (positive = faint evidence hurts binary weighting more);
# H1avg: H1 averaged over lambda 0.5, 1, 2 (considered alternative endpoint). All at lambda = 1 unless stated.
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.heldout import phase3_lib as L

P3 = Path("results/heldout/phase3_power_design")
SEED_BOOT = 20261214
SEL = json.loads(Path("results/heldout_freeze/frozen.json").read_text())["selected_lambda"]
B = 10000


def contrasts(data):
    """Per-trajectory contrast arrays (n_scenes x 16) for every hypothesis, condition and endpoint."""
    t = data["traj"]
    out = {}
    for c in L.CONDS:
        for ep in ["C", "P"]:
            g = lambda m, l=1: t[(c, m, l, ep)]
            out[("H1", c, ep)] = g("M2A@0.5") - g("B3A@0.5")
            out[("H2", c, ep)] = g("M2D@0.05") - g("B3D@0.05")
            out[("H3", c, ep)] = (g("B3D@0.05") - g("B3A@0.5")) - (g("M2D@0.05") - g("M2A@0.5"))
            out[("H1avg", c, ep)] = np.mean([g("M2A@0.5", l) - g("B3A@0.5", l) for l in L.LAMS], axis=0)
            # validation-selected operating points (frozen.json): added after review 1 (finding 4)
            out[("H1sel", c, ep)] = g("M2A@0.5", SEL[c]["M2A@0.5"]) - g("B3A@0.5", SEL[c]["B3A@0.5"])
            out[("H2sel", c, ep)] = g("M2D@0.05", SEL[c]["M2D@0.05"]) - g("B3D@0.05", SEL[c]["B3D@0.05"])
            for l in [0.5, 2]:
                out[(f"H1_lam{l:g}", c, ep)] = g("M2A@0.5", l) - g("B3A@0.5", l)
                out[(f"H2_lam{l:g}", c, ep)] = g("M2D@0.05", l) - g("B3D@0.05", l)
    return out


def describe(dt, dt_other, strat, R):
    """dt: per-trajectory contrast (n x 16); dt_other: the other endpoint's contrast for the correlation."""
    d = dt.mean(1)
    n = len(d)
    sd = d.std(ddof=1)
    sw2 = dt.var(1, ddof=1).mean()                       # within-scene variance of a single paired trajectory
    sb2 = sd ** 2 - sw2 / L.K_TRAJ                       # between-scene variance of the true scene contrast
    boot_sd = d[R].std(1, ddof=1)
    boot_mean = d[R].mean(1)
    order = np.argsort(d)                                # most favourable to A (most negative) first
    loo = (d.sum() - d) / (n - 1)
    out = {"n": n, "mean": d.mean(), "sd": sd, "se": sd / np.sqrt(n), "E_d2": np.mean(d ** 2),
           "sd_boot_lo": np.percentile(boot_sd, 2.5), "sd_boot_hi": np.percentile(boot_sd, 97.5),
           "mean_boot_lo": np.percentile(boot_mean, 2.5), "mean_boot_hi": np.percentile(boot_mean, 97.5),
           "frac_tied": float(np.mean(d == 0)), "n_neg": int((d < 0).sum()), "n_pos": int((d > 0).sum()),
           "corr_with_other_endpoint": float(np.corrcoef(d, dt_other.mean(1))[0, 1]),
           "sigma_within_traj": np.sqrt(sw2), "sigma_between": np.sqrt(max(sb2, 0.0)),
           "share_var_within_K16": (sw2 / L.K_TRAJ) / sd ** 2,
           "loo_max_abs_change": float(np.abs(loo - d.mean()).max()),
           "mean_without_top1": float(np.delete(d, order[:1]).mean()), "mean_without_top3": float(np.delete(d, order[:3]).mean()),
           "mean_without_top5": float(np.delete(d, order[:5]).mean()),
           "mean_without_top5_bottom5": float(np.delete(d, np.r_[order[:5], order[-5:]]).mean())}
    for s in ["floor", "raised"]:
        m = strat == s
        out[f"mean_{s}"], out[f"sd_{s}"], out[f"n_{s}"] = d[m].mean(), d[m].std(ddof=1), int(m.sum())
    return out, d


def main():
    data = L.load_data()
    strat = data["stratum"]
    nf, nr = data["nf"], data["nr"]
    rng = np.random.default_rng(SEED_BOOT)
    R = np.hstack([rng.integers(0, nf, size=(B, nf)), nf + rng.integers(0, nr, size=(B, nr))])
    con = contrasts(data)
    rows, per_scene, values = [], {}, {}
    for (h, c, ep), dt in con.items():
        other = con[(h, c, "P" if ep == "C" else "C")]
        o, d = describe(dt, other, strat, R)
        rows.append({"hypothesis": h, "condition": c, "endpoint": "collision" if ep == "C" else "path", **o})
        per_scene[f"{h}|{c}|{ep}"] = d
        if ep == "C":
            unit = 3 * L.K_TRAJ if h == "H1avg" else L.K_TRAJ   # lambda average: multiples of 1/48
            k = np.rint(d * unit).astype(int)
            assert np.allclose(k / unit, d)
            u, cnt = np.unique(k[k != 0], return_counts=True)
            values[f"{h}|{c}"] = {int(a): int(b) for a, b in zip(u, cnt)}
    df = pd.DataFrame(rows)
    df.to_csv(P3 / "descriptives.csv", index=False)
    np.savez_compressed(P3 / "per_scene_contrasts.npz", stratum=strat, **{k.replace("|", "__"): v for k, v in per_scene.items()})
    (P3 / "descriptives.json").write_text(json.dumps({"eligible": {"floor": nf, "raised": nr}, "n_free": data["n_free"],
                                                       "n_goal_blocked": data["n_blocked"],
                                                       "nonzero_collision_contrast_values_x16": values,
                                                       "bootstrap": {"replicates": B, "seed": SEED_BOOT}}, indent=1))
    return df, values


if __name__ == "__main__":
    df, values = main()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    show = df[df.condition == "noise_0.05"].copy()
    for col in ["mean", "sd", "se", "sd_boot_lo", "sd_boot_hi", "sigma_between", "sigma_within_traj", "mean_floor",
                "mean_raised", "sd_floor", "sd_raised", "loo_max_abs_change", "mean_without_top3", "mean_without_top5",
                "mean_without_top5_bottom5"]:
        show[col] = 100 * show[col]
    print(show[["hypothesis", "endpoint", "mean", "sd", "se", "sd_boot_lo", "sd_boot_hi", "frac_tied", "n_neg", "n_pos",
                "corr_with_other_endpoint", "sigma_between", "sigma_within_traj", "share_var_within_K16", "mean_floor",
                "mean_raised", "sd_floor", "sd_raised", "loo_max_abs_change", "mean_without_top3", "mean_without_top5",
                "mean_without_top5_bottom5"]].round(3).to_string())
    print(df[(df.hypothesis.isin(["H1", "H2", "H3"]))][["hypothesis", "condition", "endpoint", "mean", "sd", "frac_tied",
                                                        "corr_with_other_endpoint"]].assign(mean=lambda z: 100 * z["mean"], sd=lambda z: 100 * z.sd).round(3).to_string())
    for k, v in values.items():
        if k.split("|")[0] in ["H1", "H2", "H3"]:
            print(k, v)

# Phase 3, part 3: analytical sample sizes and empirically informed power / Type I simulations.
#   python -m experiments.heldout.phase3_descriptives   (first)
#   python -m experiments.heldout.phase3_power [--quick]
# -> results/heldout/phase3_power_design/{sample_sizes.csv, power_results.csv, tilt_diagnostics.csv}
# Statistical simulation only: scenes are resampled from observed per-scene paired outcomes (support preserved);
# alternatives/nulls by exponential tilting within strata, or by partial A/B label swaps. No planning is run.
# Orientation: all contrasts are coded so that NEGATIVE = favourable to the hypothesis (H3 is sign-flipped:
# d = -(I) so that a positive interaction is negative here). Tests are one-sided at alpha = 0.025 unless stated.
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from experiments.heldout import phase3_lib as L

P3 = Path("results/heldout/phase3_power_design")
ALPHA = 0.025
Z_A = stats.norm.ppf(1 - ALPHA)
ALPHA_PATH = 0.005
BOUND_C = 1.0      # set per job for H3 (interaction contrasts lie in [-2, 2])
NI_MARGINS = [0.025, 0.05, 0.10]           # metres; 0.05 m is the proposed margin (justification in POWER_ANALYSIS.md)
N_GRID = [283, 500, 750, 1000, 1250, 1500, 2000, 2500, 3000, 3500, 4000, 5000, 6000]
SEED = 20261217


def load_contrasts():
    z = np.load(P3 / "per_scene_contrasts.npz")
    strat = z["stratum"]
    get = lambda h, c, ep: z[f"{h}__{c}__{ep}"]
    out = {}
    for c in L.CONDS:
        out[("H1", c)] = (get("H1", c, "C"), get("H1", c, "P"))
        out[("H2", c)] = (get("H2", c, "C"), get("H2", c, "P"))
        out[("H3", c)] = (-get("H3", c, "C"), -get("H3", c, "P"))      # sign-flipped: negative = interaction present
    return out, strat


# ------------------------------------------------------------------ tests on one simulated dataset
def tests_one(dC, dE):
    k = np.rint(dC * L.K_TRAJ).astype(np.int64)
    p_exact = L.signflip_exact_p(k, "less")
    n = len(dC)
    tC = L.paired_t(dC)
    out = {"C_exact": p_exact <= ALPHA, "C_t": tC <= -stats.t.ppf(1 - ALPHA, n - 1)}
    # exact bounded-mean e-test (review 2): H3 contrasts lie in [-2, 2], others in [-1, 1]
    bound = 2.0 if np.abs(dC).max() > 1 + 1e-12 or BOUND_C == 2.0 else 1.0
    out["C_evalue"] = L.bounded_mean_evalue(dC, bound=bound) >= 1 / ALPHA
    sdE = dE.std(ddof=1)
    tcrit = stats.t.ppf(1 - ALPHA, n - 1)
    out["E_sup_t"] = dE.mean() / (sdE / np.sqrt(n)) <= -tcrit
    out["E_sup_z"] = float(L.signflip_z(dE)) <= -Z_A
    out["E_sup_johnson"] = L.johnson_t(dE) <= -tcrit
    for m in NI_MARGINS:
        out[f"E_NI{int(round(100 * m))}_t"] = (dE.mean() - m) / (sdE / np.sqrt(n)) <= -tcrit
    out["E_NI5_johnson"] = L.johnson_t(dE, 0.05) <= -tcrit
    out["IUT_C_NI5"] = out["C_exact"] and out["E_NI5_t"]
    out["IUT_C_sup"] = out["C_exact"] and out["E_sup_t"]
    out["IUT_C_NI5_johnson"] = out["C_exact"] and out["E_NI5_johnson"]
    # proposed rule: path components by Johnson t at nominal one-sided 0.005 (absorbs skewness-induced size inflation)
    t005 = stats.t.ppf(1 - ALPHA_PATH, n - 1)
    out["E_sup_johnson_a005"] = L.johnson_t(dE) <= -t005
    out["E_NI5_johnson_a005"] = L.johnson_t(dE, 0.05) <= -t005
    out["E_sup_t_a005"] = dE.mean() / (sdE / np.sqrt(n)) <= -t005
    out["E_NI5_t_a005"] = (dE.mean() - 0.05) / (sdE / np.sqrt(n)) <= -t005
    # decision rules after independent review 2: plain paired t (monotone in the mean) at nominal one-sided 0.005
    out["PRIMARY"] = out["C_evalue"] and out["E_NI5_t_a005"]               # H1/H2 primary decision (final rule)
    out["JOINT_SUP"] = out["C_evalue"] and out["E_sup_t_a005"]            # joint-superiority decision (final rule)
    out["PRIMARY_signflip"] = out["C_exact"] and out["E_NI5_t_a005"]       # asymptotic alternative (not decisive)
    out["PRIMARY_johnson_superseded"] = out["C_exact"] and out["E_NI5_johnson_a005"]
    return out


def stratum_weights(dC, dE, strat, mC, mE, r, var_mode="fixed"):
    """Tilted resampling weights per stratum with E[dC]=mC, E[dE]=mE (same in every stratum) and variances r x the
    observed stratum variances (var_mode 'fixed') or free (var_mode 'free': mean-only tilt)."""
    W = {}
    for s in ["floor", "raised"]:
        m = strat == s
        c, e = dC[m], dE[m]
        if var_mode == "free":
            w = L.tilt_moments(c, e, mC, mE)
        else:
            w = L.tilt_moments(c, e, mC, mE, vC=r * c.var(), vE=r * e.var())
        W[s] = (np.where(m)[0], w)
    return W


def simulate(job):
    """job: dict with dC, dE, strat, W (stratum -> (idx, weights)) or swap_q, n_list, n_sims, seed."""
    global BOUND_C
    rng = np.random.default_rng(job["seed"])
    dC, dE, strat = job["dC"], job["dE"], job["strat"]
    BOUND_C = 2.0 if job["meta"]["hypothesis"] == "H3" else 1.0
    frac_f = np.mean(strat == "floor")
    res = []
    for n in job["n_list"]:
        nf = int(round(n * frac_f))
        acc = None
        for _ in range(job["n_sims"]):
            if job.get("W") is not None:
                idx = np.concatenate([rng.choice(job["W"]["floor"][0], nf, p=job["W"]["floor"][1]),
                                      rng.choice(job["W"]["raised"][0], n - nf, p=job["W"]["raised"][1])])
                c, e = dC[idx], dE[idx]
            else:                                   # stratified bootstrap + partial label swap with probability q
                fi, ri = np.where(strat == "floor")[0], np.where(strat == "raised")[0]
                idx = np.concatenate([rng.choice(fi, nf), rng.choice(ri, n - nf)])
                flip = np.where(rng.random(n) < job["swap_q"], -1.0, 1.0)
                c, e = dC[idx] * flip, dE[idx] * flip
            t = tests_one(c, e)
            acc = {k: int(v) for k, v in t.items()} if acc is None else {k: acc[k] + int(v) for k, v in t.items()}
        for k, v in acc.items():
            p = v / job["n_sims"]
            res.append({**job["meta"], "n": n, "test": k, "rate": p, "mcse": np.sqrt(p * (1 - p) / job["n_sims"]),
                        "n_sims": job["n_sims"]})
    return res


def analytic_tables(desc):
    rows = []
    get = lambda h, ep: desc[(desc.hypothesis == h) & (desc.condition == "noise_0.05") & (desc.endpoint == ep)].iloc[0]
    alphas = {"fixed-sequence (one-sided 0.025)": 0.025, "Bonferroni over 2 (one-sided 0.0125)": 0.0125,
              "one-sided 0.05 (sensitivity)": 0.05}
    for h in ["H1", "H2", "H3", "H1sel", "H2sel"]:     # *sel: validation-selected operating points (review 1)
        dc, de = get(h, "collision"), get(h, "path")
        sig_scen = {"observed": (dc.sd, de.sd), "bootstrap 97.5% upper": (dc.sd_boot_hi, de.sd_boot_hi),
                    "variance x1.25": (dc.sd * np.sqrt(1.25), de.sd * np.sqrt(1.25)),
                    "variance x1.5": (dc.sd * np.sqrt(1.5), de.sd * np.sqrt(1.5))}
        rho = dc.corr_with_other_endpoint
        for an, a in alphas.items():
            for sn, (sC, sE) in sig_scen.items():
                Ed2 = sC ** 2 + dc["mean"] ** 2                 # E[d^2] held fixed; sigma^2(delta) = E[d^2] - delta^2
                for pw in [0.8, 0.9, 0.95]:
                    for dpp in [0.5, 1, 1.5, 2, 3, 4]:
                        d = dpp / 100
                        s = np.sqrt(max(Ed2 - d ** 2, 1e-12))
                        rows.append({"hypothesis": h, "endpoint": "collision superiority", "alpha_rule": an, "alpha": a,
                                     "sigma_scenario": sn, "power": pw, "delta_C_pp": dpp, "delta_E_cm": np.nan,
                                     "margin_cm": np.nan, "sigma_C_pp": 100 * s, "sigma_E_cm": np.nan, "rho": np.nan,
                                     "n_required": L.n_one_sided(d, s, a, pw)})
                    for dcm in [1, 2, 3]:
                        rows.append({"hypothesis": h, "endpoint": "path superiority", "alpha_rule": an, "alpha": a,
                                     "sigma_scenario": sn, "power": pw, "delta_C_pp": np.nan, "delta_E_cm": dcm,
                                     "margin_cm": np.nan, "sigma_C_pp": np.nan, "sigma_E_cm": 100 * sE, "rho": np.nan,
                                     "n_required": L.n_one_sided(dcm / 100, sE, a, pw)})
                    for mcm in [2.5, 5, 10]:
                        rows.append({"hypothesis": h, "endpoint": "path non-inferiority (true dE = 0)", "alpha_rule": an,
                                     "alpha": a, "sigma_scenario": sn, "power": pw, "delta_C_pp": np.nan, "delta_E_cm": 0,
                                     "margin_cm": mcm, "sigma_C_pp": np.nan, "sigma_E_cm": 100 * sE, "rho": np.nan,
                                     "n_required": L.n_one_sided(mcm / 100, sE, a, pw)})
                    for dpp in [0.5, 1, 1.5, 2, 3, 4]:
                        s = np.sqrt(max(Ed2 - (dpp / 100) ** 2, 1e-12))
                        for dcm in [1, 2, 3]:
                            rows.append({"hypothesis": h, "endpoint": "joint superiority (IUT)", "alpha_rule": an, "alpha": a,
                                         "sigma_scenario": sn, "power": pw, "delta_C_pp": dpp, "delta_E_cm": dcm,
                                         "margin_cm": np.nan, "sigma_C_pp": 100 * s, "sigma_E_cm": 100 * sE, "rho": rho,
                                         "n_required": L.n_joint(dpp / 100, s, dcm / 100, sE, rho, a, pw,
                                                                 alpha_E=min(a, 0.005))})
                        # collision superiority + path NI at 5 cm, true dE = 0: IUT with effect (margin) 5 cm on path
                        for cost in [0, 2, 4]:          # true path cost (cm); NI distance = 5 - cost
                            rows.append({"hypothesis": h,
                                         "endpoint": f"collision superiority + path NI 5 cm (IUT, true path cost +{cost} cm)",
                                         "alpha_rule": an, "alpha": a, "sigma_scenario": sn, "power": pw, "delta_C_pp": dpp,
                                         "delta_E_cm": -cost, "margin_cm": 5, "sigma_C_pp": 100 * s, "sigma_E_cm": 100 * sE,
                                         "rho": rho, "alpha_path": min(a, 0.005),
                                         "n_required": L.n_joint(dpp / 100, s, (5 - cost) / 100, sE, rho, a, pw,
                                                                 alpha_E=min(a, 0.005))})
    # more trajectories per scene (sampler seeds): sigma^2(K) = sigma_b^2 + sigma_w^2 / K
    for h in ["H1", "H2", "H3"]:
        dc = get(h, "collision")
        for K in [16, 32, 48, 64]:
            s = np.sqrt(dc.sigma_between ** 2 + dc.sigma_within_traj ** 2 / K)
            rows.append({"hypothesis": h, "endpoint": f"collision superiority, K = {K} trajectories per scene",
                         "alpha_rule": "fixed-sequence (one-sided 0.025)", "alpha": 0.025, "sigma_scenario": "observed",
                         "power": 0.9, "delta_C_pp": 1, "delta_E_cm": np.nan, "margin_cm": np.nan, "sigma_C_pp": 100 * s,
                         "sigma_E_cm": np.nan, "rho": np.nan, "n_required": L.n_one_sided(0.01, s, 0.025, 0.9),
                         "trajectory_runs_per_method": K * L.n_one_sided(0.01, s, 0.025, 0.9)})
    return pd.DataFrame(rows)


def analytic_power_curves(desc):
    rows = []
    get = lambda h, ep: desc[(desc.hypothesis == h) & (desc.condition == "noise_0.05") & (desc.endpoint == ep)].iloc[0]
    rng = np.random.default_rng(SEED + 1)
    for h in ["H1", "H2", "H3"]:
        dc, de = get(h, "collision"), get(h, "path")
        Ed2 = dc.sd ** 2 + dc["mean"] ** 2
        obs = abs(dc["mean"])
        for n in N_GRID:
            for dpp in [0.5, 0.75, 1, 1.5, 2, 3, 4]:
                s = np.sqrt(Ed2 - (dpp / 100) ** 2)
                rows.append({"source": "analytic", "hypothesis": h, "scenario": f"delta_C={dpp}pp, sigma observed",
                             "delta_C_pp": dpp, "delta_E_cm": np.nan, "r": 1.0, "n": n, "test": "C (normal/t approx.)",
                             "rate": L.power_t(dpp / 100, s, n)})
                rows.append({"source": "analytic", "hypothesis": h, "scenario": f"delta_C={dpp}pp, variance x1.5",
                             "delta_C_pp": dpp, "delta_E_cm": np.nan, "r": 1.5, "n": n, "test": "C (normal/t approx.)",
                             "rate": L.power_t(dpp / 100, np.sqrt(1.5) * s, n)})
            # assurance: power averaged over an effect prior N(f x observed, observed s.e.), f = 0.5 and 0.75
            for f in [0.5, 0.75]:
                draws = rng.normal(f * obs, dc.se, 20000)
                pw = np.mean([L.power_z(d, np.sqrt(max(Ed2 - d ** 2, 1e-12)), n) if d > 0 else
                              stats.norm.sf(Z_A - d / dc.sd * np.sqrt(n)) for d in draws])
                rows.append({"source": "analytic assurance", "hypothesis": h,
                             "scenario": f"prior N({f:g} x observed {100 * obs:.2f}pp, s.e. {100 * dc.se:.2f}pp)",
                             "delta_C_pp": 100 * f * obs, "delta_E_cm": np.nan, "r": 1.0, "n": n, "test": "C (normal approx.)",
                             "rate": pw})
    return pd.DataFrame(rows)


def build_jobs(con, strat, quick):
    ns_pow = 300 if quick else 2000
    ns_t1 = 1000 if quick else 10000
    n_list = [283, 1000, 2000] if quick else N_GRID
    jobs, diag = [], []
    seed = SEED

    def add(h, dC, dE, meta, W=None, q=None, nl=None, nsims=ns_pow):
        nonlocal seed
        seed += 1
        jobs.append({"dC": dC, "dE": dE, "strat": strat, "W": W, "swap_q": q, "n_list": nl or n_list, "n_sims": nsims,
                     "seed": seed, "meta": {"hypothesis": h, **meta}})

    def tilt(h, dC, dE, mC, mE, r, label, **kw):
        try:
            W = stratum_weights(dC, dE, strat, mC, mE, r)
        except ValueError as err:
            diag.append({"hypothesis": h, "scenario": label, "feasible": False, "note": str(err)})
            return
        fw = {s: float(W[s][1] @ (dC[W[s][0]] == 0)) for s in W}
        def wcorr(a, b, w):
            cv = np.cov(a, b, aweights=w)
            return float(cv[0, 1] / np.sqrt(cv[0, 0] * cv[1, 1]))
        cw = {s: wcorr(dC[W[s][0]], dE[W[s][0]], W[s][1]) for s in W}
        ess = {s: float(1 / np.sum(W[s][1] ** 2)) for s in W}
        diag.append({"hypothesis": h, "scenario": label, "feasible": True, "tied_floor": fw["floor"], "tied_raised": fw["raised"],
                     "corr_floor": cw["floor"], "corr_raised": cw["raised"], "ess_floor": ess["floor"], "ess_raised": ess["raised"]})
        add(h, dC, dE, {"source": "simulation (tilting)", "scenario": label, "delta_C_pp": -100 * mC, "delta_E_cm": -100 * mE,
                        "r": r}, W=W, **kw)

    dC1, dE1 = con[("H1", "noise_0.05")]
    dC2, dE2 = con[("H2", "noise_0.05")]
    dC3, dE3 = con[("H3", "noise_0.05")]
    # ---- Type I error (collision tests; path NI at its boundary)
    for h, (dC, dE) in [("H1", (dC1, dE1)), ("H2", (dC2, dE2)), ("H3", (dC3, dE3))]:
        NL = [283, 1500, 3000]
        add(h, dC, dE, {"source": "type I (label swap q=0.5, symmetric null)", "scenario": "null_symmetric",
                        "delta_C_pp": 0.0, "delta_E_cm": 0.0, "r": 1.0}, q=0.5, nl=NL, nsims=ns_t1)
        for r in [1.0, 1.5]:
            tilt(h, dC, dE, 0.0, float(dE.mean()), r, f"null_tilted_C0_r{r:g}", nl=NL, nsims=ns_t1)
        for r in [1.0, 1.5]:
            tilt(h, dC, dE, float(dC.mean()), 0.05, r, f"null_NI_boundary_dE=+5cm_r{r:g}", nl=NL, nsims=ns_t1)
            tilt(h, dC, dE, float(dC.mean()), 0.10, r, f"null_NI_interior_dE=+10cm_r{r:g}", nl=NL, nsims=ns_t1)
            tilt(h, dC, dE, float(dC.mean()), 0.0, r, f"null_path_sup_dE=0_r{r:g}", nl=NL, nsims=ns_t1)
        # stratum heterogeneity with overall mean 0: floor and raised effects of opposite sign
        try:
            ff = np.mean(strat == "floor")
            W = {}
            for s_, mC in [("floor", -0.01), ("raised", 0.01 * ff / (1 - ff))]:
                m = strat == s_
                W[s_] = (np.where(m)[0], L.tilt_moments(dC[m], dE[m], mC, float(dE[m].mean())))
            add(h, dC, dE, {"source": "type I (stratum heterogeneity)", "scenario": "null_heterogeneous_strata",
                            "delta_C_pp": 0.0, "delta_E_cm": np.nan, "r": np.nan}, W=W, nl=NL, nsims=ns_t1)
        except ValueError as err:
            diag.append({"hypothesis": h, "scenario": "null_heterogeneous_strata", "feasible": False, "note": str(err)})
    # ---- stress nulls on synthetic supports (review 2): rare-event collision nulls and skewed path nulls
    def pool_job(label, vals_C, vals_E, probs, nl, kind):
        vals_C, vals_E, probs = map(np.asarray, (vals_C, vals_E, probs))
        k = len(vals_C)
        pool_C = np.concatenate([vals_C, vals_C])
        pool_E = np.concatenate([vals_E, vals_E])
        pool_s = np.array(["floor"] * k + ["raised"] * k)
        W = {"floor": (np.arange(k), probs / probs.sum()), "raised": (np.arange(k, 2 * k), probs / probs.sum())}
        add("stress", pool_C, pool_E, {"source": f"type I (stress, {kind})", "scenario": label,
                                       "delta_C_pp": 100 * float(vals_C @ probs / probs.sum()),
                                       "delta_E_cm": 100 * float(vals_E @ probs / probs.sum()), "r": np.nan},
            W=W, nl=nl, nsims=ns_t1)
        jobs[-1]["strat"] = pool_s
    NLs = [283, 1500, 3000]
    for pi in [0.06, 0.15]:
        # rare large unfavourable outcome (A collides 16/16 where B never does), many small favourable ones; mean 0
        pool_job(f"null_rare_unfavourable_pi{pi:g}", [0.0, -1 / 16, 1.0], [0.0, 0.0, 0.0],
                 [1 - pi, pi * 16 / 17, pi / 17], NLs, "rare event")
        # mirror image: rare large favourable outcome, many small unfavourable ones; mean 0
        pool_job(f"null_rare_favourable_pi{pi:g}", [0.0, 1 / 16, -1.0], [0.0, 0.0, 0.0],
                 [1 - pi, pi * 16 / 17, pi / 17], NLs, "rare event")
    for mu, tag in [(0.05, "NI boundary"), (0.10, "NI interior +10cm"), (0.0, "superiority boundary")]:
        # strongly skewed path distributions with mean mu (reviewer's Johnson counterexample shape and its mirror)
        pool_job(f"null_path_leftskew_mean{100 * mu:g}cm", [0.0, 0.0], [mu + 0.01, mu - 0.99], [0.99, 0.01], NLs, tag)
        pool_job(f"null_path_rightskew_mean{100 * mu:g}cm", [0.0, 0.0], [mu - 0.01, mu + 0.99], [0.99, 0.01], NLs, tag)

    # ---- power, H1
    for r in [1.0, 1.5]:
        for dpp in [0.5, 0.75, 1.0, 1.5, 1.77]:
            for dcm in [0.0, 2.0, -2.0, -4.0]:            # negative dcm = path COST of +2 / +4 cm (review 2)
                tilt("H1", dC1, dE1, -dpp / 100, -dcm / 100, r, f"dC={dpp}pp dE={dcm}cm r={r:g}")
    for f in [0.5, 0.75, 1.0]:                     # label-swap sensitivity: effect = f x observed on both endpoints
        add("H1", dC1, dE1, {"source": "simulation (label swap)", "scenario": f"swap, {f:g} x observed",
                             "delta_C_pp": -100 * f * dC1.mean(), "delta_E_cm": -100 * f * dE1.mean(), "r": np.nan},
            q=(1 - f) / 2)
    # ---- power, H2 and H3
    for r in [1.0, 1.5]:
        for dpp in [1.0, 2.0, 3.0, 4.0]:
            tilt("H2", dC2, dE2, -dpp / 100, 0.0, r, f"dC={dpp}pp dE=0cm r={r:g}")
        for dpp in [1.0, 2.0, 3.0]:
            tilt("H3", dC3, dE3, -dpp / 100, float(dE3.mean()), r, f"I={dpp}pp r={r:g}")
    return jobs, diag


def sequence_power(con_all, strat, quick):
    """Joint resampling of all four methods' contrasts (noise_0.05) to get fixed-sequence power
    H1 (C sup & E NI 5 cm) -> H2 (C sup & E NI 5 cm) -> H3 (C interaction). Multi-contrast tilting."""
    dC1, dE1 = con_all[("H1", "noise_0.05")]
    dC2, dE2 = con_all[("H2", "noise_0.05")]
    dC3 = con_all[("H3", "noise_0.05")][0]
    targets = {"planning (H1 1pp, H2 2pp, dE 0)": (-0.01, 0.0, -0.02, 0.0),
               "optimistic (H1 1.5pp, H2 3pp, dE 0)": (-0.015, 0.0, -0.03, 0.0),
               "pessimistic (H1 0.75pp, H2 1.5pp, dE 0)": (-0.0075, 0.0, -0.015, 0.0)}
    rng = np.random.default_rng(SEED + 99)
    nsims = 300 if quick else 2000
    rows = []
    for name, tg in targets.items():
        W, mode = {}, "means + variances held at observed (r = 1)"
        try:
            for s in ["floor", "raised"]:
                m = strat == s
                cols = [dC1[m], dE1[m], dC2[m], dE2[m]]
                T = np.column_stack(cols + [c ** 2 for c in cols] + [dC3[m] ** 2])
                imp3 = tg[2] - tg[0]                                  # implied mean of dC3 = dC2 - dC1
                tgt = list(tg) + [c.var() + t ** 2 for c, t in zip(cols, tg)] + [dC3[m].var() + imp3 ** 2]
                W[s] = (np.where(m)[0], L.tilt_weights(T, tgt))
        except ValueError:
            W, mode = {}, "means only (variance-constrained tilt infeasible; optimistic)"
            for s in ["floor", "raised"]:
                m = strat == s
                W[s] = (np.where(m)[0], L.tilt_weights(np.column_stack([dC1[m], dE1[m], dC2[m], dE2[m]]), tg))
        frac_f = np.mean(strat == "floor")
        for n in ([1000, 2000] if quick else [1000, 1500, 2000, 2500, 3000, 4000, 5000]):
            nf = int(round(n * frac_f))
            cnt = np.zeros(3)
            for _ in range(nsims):
                idx = np.concatenate([rng.choice(W["floor"][0], nf, p=W["floor"][1]),
                                      rng.choice(W["raised"][0], n - nf, p=W["raised"][1])])
                t1 = tests_one(dC1[idx], dE1[idx])["PRIMARY"]
                t2 = t1 and tests_one(dC2[idx], dE2[idx])["PRIMARY"]
                t3 = t2 and L.bounded_mean_evalue(dC3[idx], bound=2.0) >= 1 / ALPHA
                cnt += [t1, t2, t3]
            implied_I = (tg[0] - tg[2]) * 100           # I = H1 diff - H2 diff (A - B coding)
            for j, step in enumerate(["step 1: H1", "steps 1-2: H1 and H2", "steps 1-3: H1, H2 and H3"]):
                p = cnt[j] / nsims
                rows.append({"source": "simulation (multi-contrast tilting)", "hypothesis": "sequence", "scenario": name,
                             "delta_C_pp": np.nan, "delta_E_cm": 0.0, "r": np.nan, "n": n, "test": step, "rate": p,
                             "mcse": np.sqrt(p * (1 - p) / nsims), "n_sims": nsims,
                             "note": f"implied H3 interaction {implied_I:+.2f}pp; tilt: {mode}"})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    desc = pd.read_csv(P3 / "descriptives.csv")
    ss = analytic_tables(desc)
    con, strat = load_contrasts()
    jobs, diag = build_jobs(con, strat, args.quick)
    with ProcessPoolExecutor(args.workers) as ex:
        sim = [r for res in ex.map(simulate, jobs) for r in res]
    seq = sequence_power(con, strat, args.quick)
    curves = analytic_power_curves(desc)
    power = pd.concat([pd.DataFrame(sim), pd.DataFrame(seq), curves], ignore_index=True)
    suffix = "_quick" if args.quick else ""
    ss.to_csv(P3 / f"sample_sizes{suffix}.csv", index=False)
    power.to_csv(P3 / f"power_results{suffix}.csv", index=False)
    pd.DataFrame(diag).to_csv(P3 / f"tilt_diagnostics{suffix}.csv", index=False)
    print("jobs", len(jobs), "rows", len(power))


if __name__ == "__main__":
    main()

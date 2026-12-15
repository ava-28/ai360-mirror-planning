# Phase 3, part 3b (after independent review 3): power and Type I of the FINAL candidate decision rules.
#   python -m experiments.heldout.phase3_power_final [--quick] [--workers 12]
# -> results/heldout/phase3_power_design/{power_final.csv, type1_final.csv, sequence_final.csv, tilt_final.csv}
# Statistical simulation only (resampling of observed per-scene paired outcomes; no planning).
#
# Candidate rules (one-sided, A - B coding, negative = A better):
#   collision: exact bounded-mean e-test, bound 1 (H3: 2), alpha 0.025
#   path NI / superiority, two candidates:
#     "t005": ordinary paired t at nominal 0.005 (pointwise asymptotic validity only)
#     "eB":   exact bounded-mean e-test on the CLIPPED difference clip(d_E, -B, B), alpha 0.025, B in {5, 8} m
#             (exact for the clipped-mean estimand; equals the mean when no |d_E| exceeds B)
# Sampling: scenes i.i.d. from the generator mixture: the floor count is Binomial(n, observed floor share) in every
# replicate (random mixture), then exponential tilting within strata (as in phase3_power.py).
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.heldout import phase3_lib as L
from experiments.heldout.phase3_power import load_contrasts, stratum_weights
from scipy import stats

P3 = Path("results/heldout/phase3_power_design")
ALPHA, ALPHA_T = 0.025, 0.005
MARGINS = [0.025, 0.05, 0.075, 0.10]
BOUNDS = [5.0, 8.0]
SEED = 20261218


def path_rules(dE, n):
    out = {}
    sd = dE.std(ddof=1)
    t005 = stats.t.ppf(1 - ALPHA_T, n - 1)
    for m in [0.0] + MARGINS:
        tag = "sup" if m == 0 else f"NI{100 * m:g}"
        out[f"E_{tag}_t005"] = (dE.mean() - m) / (sd / np.sqrt(n)) <= -t005
        for B in BOUNDS:
            out[f"E_{tag}_e{B:g}"] = bool(L.bounded_mean_reject(np.clip(dE, -B, B), B, m, ALPHA))
    return out


def tests_final(dC, dE, bound_C):
    n = len(dC)
    out = {"C_e": bool(L.bounded_mean_reject(dC, bound_C, 0.0, ALPHA))}
    out.update(path_rules(dE, n))
    for rule in ["t005"] + [f"e{B:g}" for B in BOUNDS]:
        for m in MARGINS:
            out[f"PRIMARY_NI{100 * m:g}_{rule}"] = out["C_e"] and out[f"E_NI{100 * m:g}_{rule}"]
        out[f"JOINT_SUP_{rule}"] = out["C_e"] and out[f"E_sup_{rule}"]
    return out


def draw(rng, W, n, ff):
    nf = rng.binomial(n, ff)                                  # random floor/raised mixture
    return np.concatenate([rng.choice(W["floor"][0], nf, p=W["floor"][1]),
                           rng.choice(W["raised"][0], n - nf, p=W["raised"][1])])


def simulate(job):
    rng = np.random.default_rng(job["seed"])
    dC, dE = job["dC"], job["dE"]
    res = []
    for n in job["n_list"]:
        acc = None
        for _ in range(job["n_sims"]):
            idx = draw(rng, job["W"], n, job["ff"])
            t = tests_final(dC[idx], dE[idx], job["bound_C"])
            acc = {k: int(v) for k, v in t.items()} if acc is None else {k: acc[k] + int(v) for k, v in t.items()}
        for k, v in acc.items():
            p = v / job["n_sims"]
            res.append({**job["meta"], "n": n, "test": k, "rate": p, "mcse": np.sqrt(p * (1 - p) / job["n_sims"]),
                        "n_sims": job["n_sims"]})
    return res


def synthetic_W(vals_C, vals_E, probs):
    """Pool with identical floor/raised halves (synthetic outcome types not present in the data)."""
    k = len(vals_C)
    pr = np.asarray(probs, float) / np.sum(probs)
    dC = np.concatenate([vals_C, vals_C]).astype(float)
    dE = np.concatenate([vals_E, vals_E]).astype(float)
    return dC, dE, {"floor": (np.arange(k), pr), "raised": (np.arange(k, 2 * k), pr)}


def build(con, strat, quick):
    ns_pow, ns_t1 = (300, 2000) if quick else (2000, 10000)
    NL = [3000, 4000]
    ff = float(np.mean(strat == "floor"))
    jobs, diag = [], []
    seed = SEED

    def add(h, dC, dE, W, meta, nl=NL, nsims=ns_pow, bound_C=1.0):
        nonlocal seed
        seed += 1
        jobs.append({"dC": dC, "dE": dE, "W": W, "ff": ff, "n_list": nl, "n_sims": nsims, "seed": seed,
                     "bound_C": bound_C, "meta": {"hypothesis": h, **meta}})

    def tilt(h, dC, dE, mC, mE, r, kind, **kw):
        label = f"dC={-100 * mC:g}pp cost={100 * mE:g}cm r={r:g}"
        try:
            W = stratum_weights(dC, dE, strat, mC, mE, r)
            note = "means and variances"
        except ValueError:
            try:
                W = stratum_weights(dC, dE, strat, mC, mE, r, var_mode="free")
                note = "means only (variance constraint infeasible)"
            except ValueError as err:
                diag.append({"hypothesis": h, "scenario": label, "feasible": False, "note": str(err)})
                return
        diag.append({"hypothesis": h, "scenario": label, "feasible": True, "note": note})
        add(h, dC, dE, W, {"kind": kind, "scenario": label, "delta_C_pp": -100 * mC, "path_cost_cm": 100 * mE,
                           "r": r, "tilt": note}, **kw)

    dC1, dE1 = con[("H1", "noise_0.05")]
    dC2, dE2 = con[("H2", "noise_0.05")]
    dC3, dE3 = con[("H3", "noise_0.05")]
    R = [1.0, 1.5, 1.94]                      # 1.94 = (bootstrap 97.5% SD / observed SD)^2 for H1 collision
    # ---- power grid, H1 (primary) and H2
    for dpp in [0.5, 1.0, 1.5, 2.0]:
        for cost in [0, 1, 2, 3, 4]:
            for r in R:
                tilt("H1", dC1, dE1, -dpp / 100, cost / 100, r, "power")
    for dpp in [1.0, 2.0, 3.0]:
        for cost in [0, 2, 4]:
            for r in R:
                tilt("H2", dC2, dE2, -dpp / 100, cost / 100, r, "power")
    # heterogeneous H1 effect: floor -1.4 pp, raised -0.37 pp (overall about -1 pp), no path cost
    try:
        W = {}
        for s_, mC in [("floor", -0.014), ("raised", -(0.01 - 0.014 * ff) / (1 - ff))]:
            m = strat == s_
            W[s_] = (np.where(m)[0], L.tilt_moments(dC1[m], dE1[m], mC, 0.0, vC=dC1[m].var(), vE=dE1[m].var()))
        add("H1", dC1, dE1, W, {"kind": "power", "scenario": "heterogeneous: floor -1.4pp, raised ~-0.37pp, cost 0",
                                 "delta_C_pp": 1.0, "path_cost_cm": 0.0, "r": 1.0, "tilt": "means and variances"})
    except ValueError as err:
        diag.append({"hypothesis": "H1", "scenario": "heterogeneous", "feasible": False, "note": str(err)})
    # ---- H3 standalone (collision interaction, bound 2)
    for ipp in [0.5, 1.0, 1.5, 2.0]:
        for r in R:
            tilt("H3", dC3, dE3, -ipp / 100, float(dE3.mean()), r, "power", bound_C=2.0)
    # ---- Type I at n = 3000 and 4000
    for h, (dC, dE), bc in [("H1", (dC1, dE1), 1.0), ("H2", (dC2, dE2), 1.0), ("H3", (dC3, dE3), 2.0)]:
        for r in [1.0, 1.5]:
            tilt(h, dC, dE, 0.0, float(dE.mean()), r, "type I: collision null", nsims=ns_t1, bound_C=bc)
            for m in [0.0, 0.05, 0.10]:
                tilt(h, dC, dE, float(dC.mean()), m, r, f"type I: path null at {100 * m:g} cm", nsims=ns_t1, bound_C=bc)
    stress = []
    for pi in [0.06, 0.15]:
        stress.append((f"rare unfavourable collision pi={pi:g}", [0, -1 / 16, 1], [0, 0, 0], [1 - pi, pi * 16 / 17, pi / 17]))
    for mu in [0.0, 0.05]:
        stress.append((f"path 1% +1 m outliers, mean {100 * mu:g} cm", [0, 0], [mu - 0.01, mu + 0.99], [0.99, 0.01]))
        stress.append((f"path 1% -1 m outliers, mean {100 * mu:g} cm", [0, 0], [mu + 0.01, mu - 0.99], [0.99, 0.01]))
        p5 = (0.001) / (5.0 - 0.049)                   # rare +5 m outlier inside the 5 m bound, mean exactly mu
        stress.append((f"path rare +5 m outlier (p={p5:.2e}), mean {100 * mu:g} cm", [0, 0],
                       [mu - 0.001, mu - 0.001 + 4.951 + 0.001], [1 - p5, p5]))
        # review 3 counterexample: rare +10 m outlier, beyond B = 5 m (clipped estimand below the margin), B = 8 m too
        p10 = 0.0001
        stress.append((f"path rare +10 m outlier (p=1e-4), mean {100 * mu:g} cm (review 3)", [0, 0],
                       [mu - 0.001, mu - 0.001 + 10.0], [1 - p10, p10]))
    for label, vC, vE, pr in stress:
        dC, dE, W = synthetic_W(vC, vE, pr)
        mC = float(np.dot(vC, np.asarray(pr) / np.sum(pr)))
        mE = float(np.dot(vE, np.asarray(pr) / np.sum(pr)))
        add("stress", dC, dE, W, {"kind": "type I: synthetic", "scenario": label, "delta_C_pp": -100 * mC,
                                  "path_cost_cm": 100 * mE, "r": np.nan, "tilt": "synthetic"}, nsims=ns_t1)
    return jobs, diag


def sequence(con, strat, quick, seed=SEED + 999):
    """S1 H1 primary -> S2 H2 primary -> S3 H3 -> S4 H1 path superiority; reached and standalone probabilities."""
    rng = np.random.default_rng(seed)
    nsims = 300 if quick else 2000
    ff = float(np.mean(strat == "floor"))
    dC1, dE1 = con[("H1", "noise_0.05")]
    dC2, dE2 = con[("H2", "noise_0.05")]
    dC3 = con[("H3", "noise_0.05")][0]
    rows = []
    scen = {"planning": (-0.01, -0.02), "pessimistic": (-0.0075, -0.015), "optimistic": (-0.015, -0.03)}
    for name, (h1, h2) in scen.items():
        for h1_path in [0.0, -0.02, -0.04]:                       # H1 path difference (negative = shorter paths)
            tg = [h1, h1_path, h2, 0.0]
            W, mode = {}, "means and variances"
            try:
                for s in ["floor", "raised"]:
                    m = strat == s
                    cols = [dC1[m], dE1[m], dC2[m], dE2[m]]
                    T = np.column_stack(cols + [c ** 2 for c in cols])
                    tgt = tg + [c.var() + t ** 2 for c, t in zip(cols, tg)]
                    W[s] = (np.where(m)[0], L.tilt_weights(T, tgt))
            except ValueError:
                W, mode = {}, "means only (variance constraint infeasible)"
                for s in ["floor", "raised"]:
                    m = strat == s
                    W[s] = (np.where(m)[0], L.tilt_weights(np.column_stack([dC1[m], dE1[m], dC2[m], dE2[m]]), tg))
            for rule in ["t005", "e5"]:
                for n in [3000, 4000]:
                    cnt = np.zeros(6)
                    for _ in range(nsims):
                        idx = draw(rng, W, n, ff)
                        a = tests_final(dC1[idx], dE1[idx], 1.0)
                        b = tests_final(dC2[idx], dE2[idx], 1.0)
                        s1 = a[f"PRIMARY_NI5_{rule}"]
                        s2 = b[f"PRIMARY_NI5_{rule}"]
                        s3 = bool(L.bounded_mean_reject(dC3[idx], 2.0, 0.0, ALPHA))
                        s4 = a[f"E_sup_{rule}"]
                        cnt += [s1, s1 and s2, s1 and s2 and s3, s1 and s2 and s3 and s4, s3, s4]
                    for j, step in enumerate(["S1", "S1-S2", "S1-S3", "S1-S4 (all)", "S3 standalone",
                                              "S4 standalone"]):
                        p = cnt[j] / nsims
                        rows.append({"scenario": name, "H1_dC_pp": -100 * h1, "H2_dC_pp": -100 * h2,
                                     "implied_I_pp": 100 * (h1 - h2), "H1_path_cm": 100 * h1_path, "path_rule": rule,
                                     "n": n, "step": step, "rate": p, "mcse": np.sqrt(p * (1 - p) / nsims),
                                     "n_sims": nsims, "tilt": mode})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    con, strat = load_contrasts()
    jobs, diag = build(con, strat, args.quick)
    with ProcessPoolExecutor(args.workers) as ex:
        sim = pd.DataFrame([r for res in ex.map(simulate, jobs) for r in res])
    seq = pd.DataFrame(sequence(con, strat, args.quick))
    sfx = "_quick" if args.quick else ""
    sim[sim.kind == "power"].to_csv(P3 / f"power_final{sfx}.csv", index=False)
    sim[sim.kind != "power"].to_csv(P3 / f"type1_final{sfx}.csv", index=False)
    seq.to_csv(P3 / f"sequence_final{sfx}.csv", index=False)
    pd.DataFrame(diag).to_csv(P3 / f"tilt_final{sfx}.csv", index=False)
    print("jobs", len(jobs), "power rows", int((sim.kind == "power").sum()), "type I rows",
          int((sim.kind != "power").sum()), "sequence rows", len(seq))


if __name__ == "__main__":
    main()

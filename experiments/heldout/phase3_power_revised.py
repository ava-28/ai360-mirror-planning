# Phase 3, part 3c (PI's revised design, before review 7): power and FWER of multiplicity strategies for two separate
# primary questions, both tested with the accepted exact bounded-mean e-test (one-sided, A - B, negative = A better):
#   Part A (safety, primary):  H1 collision superiority, M2A@0.5 vs B3A@0.5, nominal lambda 1 (bound 1, mu0 = 0)
#   Part B (efficiency):       H1 path superiority on the CLIPPED difference clip(d_E, -B, B), B = 5 m (mu0 = 0);
#                              optional path NI at margin m tested at the same level as Part B (NI null implies the
#                              superiority null and the e-value increases in mu0, so this costs no alpha)
#   gated secondary:           H2 collision (M2D@0.05 vs B3D@0.05), then H3 interaction (-I, bound 2), I = dC_H1 - dC_H2
# Strategies at FWER alpha = 0.025 (reject at level a iff E >= 1/a; p = min(1, 1/E) is a valid p-value):
#   FS          fixed sequence A -> B -> H2 -> H3 (graph)
#   BONF_0.8    A at 0.8 alpha, B at 0.2 alpha, no recycling; H2 -> H3 at alpha only after both
#   HOLMserial_w weighted Holm on {A, B}; H2 -> H3 at alpha only after both (serial gatekeeping)
#   CHAIN_w     safety chain A -> H2 -> H3 (weight w), efficiency B (1 - w), leftover recycled (graph)
#   BONF_w    A at w*alpha, B at (1-w)*alpha, no recycling; H2 -> H3 at alpha only if A and B both rejected
#   HOLM_w    weighted Holm on {A, B} (the rejected hypothesis passes its level to the other); then H2 -> H3 at alpha
#             only if A and B both rejected (serial gatekeeping; a closed testing procedure)
#   python -m experiments.heldout.phase3_power_revised [--quick] [--workers 14]
# -> results/heldout/phase3_power_design/{power_revised.csv, fwer_revised.csv, tilt_revised.csv}
# Statistical simulation only (resampling of observed per-scene paired outcomes, exponential tilting within strata,
# random floor/raised mixture); no planning.
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.heldout import phase3_lib as L
from experiments.heldout.phase3_power import load_contrasts
from experiments.heldout.phase3_power_final import draw

P3 = Path("results/heldout/phase3_power_design")
ALPHA = 0.025
BOUND_E = 5.0
MARGIN = 0.05
SEED = 20270301
WEIGHTS = [0.5, 0.8, 0.9]


def log_e(x, bound, mu0=0.0):
    return L.bounded_mean_log_evalue(x, bound, mu0, L.BET_LAMS)


def rej(le, level):
    return le >= np.log(1.0 / level)


def graphs():
    """Candidate multiplicity graphs (initial weights, transitions) over A, B, H2, H3 (Bretz et al. 2009)."""
    G = {"FS": ({"A": 1.0}, {"A": {"B": 1.0}, "B": {"H2": 1.0}, "H2": {"H3": 1.0}})}
    for w in WEIGHTS:
        # safety chain A -> H2 -> H3 with weight w; efficiency B with 1 - w; leftover alpha recycled between families
        G[f"CHAIN_{w:g}"] = ({"A": w, "B": 1 - w},
                             {"A": {"H2": 1.0}, "H2": {"H3": 1.0}, "H3": {"B": 1.0}, "B": {"A": 1.0}})
    return G


GRAPHS = graphs()


def procedures(leA, leB, leNI, le2, le3):
    """Decisions of every strategy from the log e-values. Returns {strategy: (A, B, NI, H2, H3)}.
    Path NI (if a margin is chosen) is tested at the level finally available to B: the NI null implies the
    superiority null and the e-value increases in mu0, so a superiority rejection implies NI and no alpha is spent."""
    le = {"A": leA, "B": leB, "H2": le2, "H3": le3}
    out = {}
    for name, (w, g) in GRAPHS.items():
        rej_, lev = L.graph_procedure(le, w, g, ALPHA)
        b = "B" in rej_
        ni = b or (lev["B"] is not None and lev["B"] > 0 and rej(leNI, lev["B"]))
        out[name] = ("A" in rej_, b, ni, "H2" in rej_, "H3" in rej_)
    # Bonferroni (preallocated alpha, no recycling); H2 -> H3 at alpha only after both primaries (serial gatekeeping)
    aa, bb = rej(leA, 0.8 * ALPHA), rej(leB, 0.2 * ALPHA)
    h2 = aa and bb and rej(le2, ALPHA)
    out["BONF_0.8"] = (aa, bb, bb or rej(leNI, 0.2 * ALPHA), h2, h2 and rej(le3, ALPHA))
    # weighted Holm on {A, B}; H2 -> H3 at alpha only after BOTH primaries (serial gatekeeping, Dmitrienko et al.)
    for w in WEIGHTS:
        a1, b1 = rej(leA, w * ALPHA), rej(leB, (1 - w) * ALPHA)
        if a1 and not b1:
            b1 = rej(leB, ALPHA)
        elif b1 and not a1:
            a1 = rej(leA, ALPHA)
        levB = ALPHA if a1 else (1 - w) * ALPHA
        h2 = a1 and b1 and rej(le2, ALPHA)
        out[f"HOLMserial_{w:g}"] = (a1, b1, b1 or rej(leNI, levB), h2, h2 and rej(le3, ALPHA))
    return out


def one_rep(c):
    dC1, dE1, dC2 = c
    leA = log_e(dC1, 1.0)
    x = np.clip(dE1, -BOUND_E, BOUND_E)
    leB, leNI = log_e(x, BOUND_E, 0.0), log_e(x, BOUND_E, MARGIN)
    le2 = log_e(dC2, 1.0)
    le3 = log_e(-(dC1 - dC2), 2.0)
    return procedures(leA, leB, leNI, le2, le3)


def simulate(job):
    rng = np.random.default_rng(job["seed"])
    D = job["D"]
    acc = {}
    for _ in range(job["n_sims"]):
        idx = draw(rng, job["W"], job["n"], job["ff"])
        res = one_rep((D[0][idx], D[1][idx], D[2][idx]))
        for s, dec in res.items():
            a, b, ni, h2, h3 = dec
            row = acc.setdefault(s, np.zeros(7))
            row += [a, b, a and b, ni, h2, h3, a or b]
    out = []
    for s, v in acc.items():
        for name, k in zip(["A_collision", "B_path_sup_clipped", "A_and_B_joint", f"B_path_NI{100 * MARGIN:g}cm",
                            "H2_reached_rejected", "H3_reached_rejected", "any_of_A_B"], range(7)):
            p = v[k] / job["n_sims"]
            out.append({**job["meta"], "n": job["n"], "strategy": s, "claim": name, "rate": p,
                        "mcse": np.sqrt(p * (1 - p) / job["n_sims"]), "n_sims": job["n_sims"]})
    return out


def weights_for(con, strat, targets, r):
    """Tilt (dC1, dE1, dC2) within strata to the target means; variances of dC1 and dE1 inflated by r, dC2 kept.
    Falls back to means only if the variance constraints are infeasible."""
    dC1, dE1 = con[("H1", "noise_0.05")]
    dC2 = con[("H2", "noise_0.05")][0]
    W, mode = {}, "means and variances"
    try:
        for s in ["floor", "raised"]:
            m = strat == s
            cols = [dC1[m], dE1[m], dC2[m]]
            T = np.column_stack(cols + [c ** 2 for c in cols])
            vf = [r, r, 1.0]
            tgt = list(targets) + [c.var() * f + t ** 2 for c, t, f in zip(cols, targets, vf)]
            W[s] = (np.where(m)[0], L.tilt_weights(T, tgt))
    except ValueError:
        W, mode = {}, "means only (variance constraint infeasible)"
        for s in ["floor", "raised"]:
            m = strat == s
            W[s] = (np.where(m)[0], L.tilt_weights(np.column_stack([dC1[m], dE1[m], dC2[m]]), list(targets)))
    return W, mode, (dC1, dE1, dC2)


def build(con, strat, quick):
    ff = float(np.mean(strat == "floor"))
    ns_pow, ns_t1 = (300, 2000) if quick else (2000, 10000)
    jobs, diag, seed = [], [], SEED
    for dpp in [0.5, 1.0, 1.5, 2.0]:
        for path_cm in [-4, -3, -2, -1.5, -1, -0.5, 0, 2]:
            for r in [1.0, 1.5, 1.94]:
                tg = (-dpp / 100, path_cm / 100, -0.02)
                try:
                    W, mode, D = weights_for(con, strat, tg, r)
                except ValueError as e:
                    diag.append({"scenario": f"{dpp} pp, {path_cm} cm, r {r}", "feasible": False, "note": str(e)})
                    continue
                seed += 1
                diag.append({"scenario": f"{dpp} pp, {path_cm} cm, r {r}", "feasible": True, "note": mode})
                jobs.append({"D": D, "W": W, "ff": ff, "n": 4000, "n_sims": ns_pow, "seed": seed,
                             "meta": {"kind": "power", "H1_dC_pp": -dpp, "H1_path_cm": path_cm, "H2_dC_pp": -2.0,
                                      "r": r, "tilt": mode}})
    # FWER configurations (n = 4000): nulls at their boundaries, combined with alternatives for the other claims
    cfgs = {"A null, B null, H2 null": (0.0, 0.0, 0.0), "A null, B alt (-2 cm), H2 alt": (0.0, -0.02, -0.02),
            "A alt (-1 pp), B null, H2 alt": (-0.01, 0.0, -0.02), "A alt, B alt, H2 null (H3 alt)": (-0.01, -0.02, 0.0),
            "A alt, B alt, H2 alt, H3 null (I = 0)": (-0.015, -0.02, -0.015),
            "A alt, B at NI boundary (+5 cm)": (-0.01, 0.05, -0.02)}
    for name, tg in cfgs.items():
        for r in [1.0, 1.5]:
            try:
                W, mode, D = weights_for(con, strat, tg, r)
            except ValueError as e:
                diag.append({"scenario": name, "feasible": False, "note": str(e)})
                continue
            seed += 1
            diag.append({"scenario": f"{name}, r {r}", "feasible": True, "note": mode})
            jobs.append({"D": D, "W": W, "ff": ff, "n": 4000, "n_sims": ns_t1, "seed": seed,
                         "meta": {"kind": "fwer", "configuration": name, "H1_dC_pp": 100 * tg[0],
                                  "H1_path_cm": 100 * tg[1], "H2_dC_pp": 100 * tg[2], "r": r, "tilt": mode}})
    return jobs, diag


FALSE = {  # which claims are false (true null) in each FWER configuration
    "A null, B null, H2 null": ["A_collision", "B_path_sup_clipped", "H2_reached_rejected"],
    "A null, B alt (-2 cm), H2 alt": ["A_collision"],
    "A alt (-1 pp), B null, H2 alt": ["B_path_sup_clipped"],
    "A alt, B alt, H2 null (H3 alt)": ["H2_reached_rejected"],
    "A alt, B alt, H2 alt, H3 null (I = 0)": ["H3_reached_rejected"],
    "A alt, B at NI boundary (+5 cm)": ["B_path_sup_clipped", "B_path_NI5cm"],
}


def fwer_table(job, rng_seed):
    """Family-wise error per strategy: probability of at least one false claim (computed per replicate)."""
    rng = np.random.default_rng(rng_seed)
    D, false = job["D"], FALSE[job["meta"]["configuration"]]
    names = ["A_collision", "B_path_sup_clipped", "B_path_NI5cm", "H2_reached_rejected", "H3_reached_rejected"]
    cnt = {}
    for _ in range(job["n_sims"]):
        idx = draw(rng, job["W"], job["n"], job["ff"])
        for s, dec in one_rep((D[0][idx], D[1][idx], D[2][idx])).items():
            d = dict(zip(names, dec))
            cnt[s] = cnt.get(s, 0) + int(any(d[k] for k in false))
    return [{**job["meta"], "strategy": s, "false_claims": ",".join(false), "fwer": v / job["n_sims"],
             "mcse": np.sqrt((v / job["n_sims"]) * (1 - v / job["n_sims"]) / job["n_sims"]), "n_sims": job["n_sims"]}
            for s, v in cnt.items()]


def run_job(job):
    global BOUND_E
    BOUND_E = job["bound"]
    if job["meta"]["kind"] == "power":
        return ("power", simulate(job))
    return ("fwer", fwer_table(job, job["seed"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--bound", type=float, default=5.0, help="clipping bound B for Part B (5 = proposed)")
    args = ap.parse_args()
    global BOUND_E
    BOUND_E = args.bound
    con, strat = load_contrasts()
    jobs, diag = build(con, strat, args.quick)
    for j in jobs:
        j["bound"] = BOUND_E
    pw, fw = [], []
    with ProcessPoolExecutor(args.workers) as ex:
        for kind, rows in ex.map(run_job, jobs):
            (pw if kind == "power" else fw).extend(rows)
    sfx = ("_quick" if args.quick else "") + ("" if args.bound == 5.0 else f"_B{args.bound:g}")
    pd.DataFrame(pw).to_csv(P3 / f"power_revised{sfx}.csv", index=False)
    pd.DataFrame(fw).to_csv(P3 / f"fwer_revised{sfx}.csv", index=False)
    pd.DataFrame(diag).to_csv(P3 / f"tilt_revised{sfx}.csv", index=False)
    print("power rows", len(pw), "fwer rows", len(fw), "infeasible", sum(not d["feasible"] for d in diag))


if __name__ == "__main__":
    main()

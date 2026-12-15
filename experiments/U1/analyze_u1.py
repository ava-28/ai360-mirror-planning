# Analysis of the full U1, exactly as fixed in experiments/U1/DESIGN.md ("Full U1").
#   python -m experiments.U1.analyze_u1
# Reads results/U1/runs/**/per_trajectory.csv; writes results/U1/{summary.md, u1_results.json},
# results/U1/tables/*.csv and results/U1/figures/*.png. Works on partial results (missing runs are listed).
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.U1.u1_config import CHECK_1000, CONDITIONS, LAMBDAS, M1_EXTRA, METHODS, OUT, stratum, val_rows

N_BOOT = 2000
BUDGETS = [0.10, 0.25, 0.50]
W_VAL = {"floor": 149 / 265, "raised": 116 / 265}          # validation mix of mirror scenes
PRIMARY = [("P1", "H1a", "blur_2", "M2D@0.05", "B3D@0.05"), ("P2", "H1a", "noise_0.05", "M2D@0.05", "B3D@0.05"),
           ("P3", "H1b", "blur_2", "M2D@0.05", "M2A@0.5"), ("P4", "H1b", "noise_0.05", "M2D@0.05", "M2A@0.5")]
EXPLORE = [("H1a at 0.5", "M2A@0.5", "B3A@0.5"), ("H1a at 0.05 (decoupled)", "M2D@0.05", "B3D@0.05"),
           ("H1b, probabilistic", "M2D@0.05", "M2A@0.5"), ("H1b, binary", "B3D@0.05", "B3A@0.5"),
           ("geometry: coupled vs decoupled 0.05", "M2A@0.05", "M2D@0.05"), ("secondary: M1 vs M2 at 0.5", "M1A@0.5", "M2A@0.5")]
COLORS = {"B3A@0.5": "#000000", "M2A@0.5": "#0072B2", "M1A@0.5": "#56B4E9", "B3D@0.05": "#D55E00",
          "M2D@0.05": "#009E73", "M2A@0.05": "#E69F00", "B0": "0.55"}
FIGS = OUT / "figures"
TABLES = OUT / "tables"
FIGS.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight",
                     "legend.frameon": False, "axes.titlelocation": "left"})

scenes = (OUT / "scenes.txt").read_text().split()
meta = {r["scene_id"]: r for r in val_rows()}
strat = np.array([stratum(meta[s]) for s in scenes])
n = len(scenes)


def run_dir(cond, method, lam, steps=500):
    return OUT / "runs" / cond / method.replace("@", "_pi") / f"lam{lam:g}_steps{steps}"


def lambdas(method):
    return LAMBDAS + (M1_EXTRA if method.startswith("M1") else [])


cache = {}


def load(cond, method, lam, steps=500):
    """Per scene x trajectory arrays (n, 16) or None if the run is not finished."""
    key = (cond, method, lam, steps)
    if key not in cache:
        d = run_dir(*key)
        if not (d / "summary.json").exists():
            cache[key] = None
        else:
            df = pd.read_csv(d / "per_trajectory.csv")
            cache[key] = {c: df.pivot(index="scene", columns="traj", values=c).reindex(scenes).to_numpy(float)
                          for c in ["collided", "path_length", "wide_detour", "clearance", "roughness"]}
            cache[key]["goal_blocked"] = df.groupby("scene").goal_blocked.first().reindex(scenes).to_numpy(bool)
    return cache[key]


b1 = {steps: load("none", "B1", 0.0, steps) for steps in [500, 1000]}
assert b1[500] is not None, "B1 at 500 steps is needed first"
elig = (strat != "free") & ~b1[500]["goal_blocked"]
groups = {"floor": np.where(elig & (strat == "floor"))[0], "raised": np.where(elig & (strat == "raised"))[0],
          "free": np.where(strat == "free")[0]}

# replicate weights: row 0 = the sample itself, rows 1.. = scenes resampled with replacement within strata
rng = np.random.default_rng(20261207)
reps = {g: np.vstack([idx] + [rng.choice(idx, len(idx)) for _ in range(N_BOOT)]) for g, idx in groups.items()}


def weights(names, mix):
    """(N_BOOT + 1, n) weights; mix gives each stratum's share of the aggregate."""
    W = np.zeros((N_BOOT + 1, n))
    for g in names:
        for b in range(N_BOOT + 1):
            np.add.at(W[b], reps[g][b], mix[g] / len(reps[g][b]))
    return W


AGG = {"weighted": weights(["floor", "raised"], W_VAL),
       "sample": weights(["floor", "raised"], {g: len(groups[g]) / (len(groups["floor"]) + len(groups["raised"]))
                                               for g in ["floor", "raised"]}),
       "floor": weights(["floor"], {"floor": 1.0}), "raised": weights(["raised"], {"raised": 1.0})}
W_FREE = weights(["free"], {"free": 1.0})


def outcomes(cond, method, lam, steps=500, agg="weighted"):
    """Replicate arrays of collision rate C, path excess E and detour excess D, or None."""
    r = load(cond, method, lam, steps)
    if r is None:
        return None
    coll = np.nan_to_num(r["collided"].mean(1))
    exc = (r["path_length"] - b1[steps]["path_length"]).mean(1)
    det = (r["wide_detour"] - b1[steps]["wide_detour"]).mean(1)
    W = AGG[agg]
    return {"C": W @ coll, "E": W @ exc, "D": W_FREE @ det}


def b1_C(steps=500, agg="weighted"):
    return AGG[agg] @ np.nan_to_num(b1[steps]["collided"].mean(1))


def points(cond, method, steps=500, agg="weighted"):
    """lambdas, E (k, B+1), C (k, B+1), with the lambda = 0 point (0, C_B1) first."""
    lam, E, C = [0.0], [np.zeros(N_BOOT + 1)], [b1_C(steps, agg)]
    ref = "none" if method == "B0" else cond
    for l in lambdas(method):
        o = outcomes(ref, method, l, steps, agg)
        if o is not None:
            lam.append(l); E.append(o["E"]); C.append(o["C"])
    return np.array(lam), np.array(E), np.array(C)


def front(E, C):
    o = np.argsort(E, kind="stable")
    keep, best = [], np.inf
    for i in o:
        if C[i] < best:
            keep.append(i)
            best = C[i]
    return E[keep], C[keep]


def c_at(E, C, e_star):
    fe, fc = front(E, C)
    return np.interp(e_star, fe, fc) if fe.min() <= e_star <= fe.max() else np.nan


def e_at(E, C, c_star):
    fe, fc = front(E, C)                                   # fc decreases along fe
    return np.interp(c_star, fc[::-1], fe[::-1]) if fc.min() <= c_star <= fc.max() else np.nan


def select(lam, E, C, D, b):
    """Selection rule from DESIGN.md on replicate b; returns the row index (never the lambda = 0 point)."""
    ok = [i for i in range(1, len(lam)) if E[i, b] <= 0.25 and D[i, b] <= 0.05]
    if not ok:
        return 1
    return min(ok, key=lambda i: (C[i, b], lam[i]))


def summarize(diffs):
    """diffs[0] = estimate, diffs[1:] = replicates (NaN where unavailable)."""
    est, boot = diffs[0], diffs[1:]
    avail = np.isfinite(boot).mean()
    out = {"estimate": float(est) if np.isfinite(est) else None, "available_share": float(avail)}
    if not np.isfinite(est) or avail < 0.95:
        out["status"] = "unavailable"
        return out
    b = boot[np.isfinite(boot)]
    p = min(1.0, 2 * min(((b <= 0).sum() + 1) / (len(b) + 1), ((b >= 0).sum() + 1) / (len(b) + 1)))
    out.update({"status": "ok", "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5)),
                "boot_mean": float(b.mean()), "p": float(p)})
    return out


def matched_path(cond, A, B, e_star, steps=500, agg="weighted"):
    _, EA, CA = points(cond, A, steps, agg)
    _, EB, CB = points(cond, B, steps, agg)
    return summarize(np.array([c_at(EA[:, b], CA[:, b], e_star) - c_at(EB[:, b], CB[:, b], e_star)
                               for b in range(N_BOOT + 1)]))


def matched_safety(cond, A, B, agg="weighted"):
    _, EA, CA = points(cond, A, agg=agg)
    _, EB, CB = points(cond, B, agg=agg)
    cb1 = b1_C(agg=agg)
    return summarize(np.array([e_at(EA[:, b], CA[:, b], cb1[b] / 2) - e_at(EB[:, b], CB[:, b], cb1[b] / 2)
                               for b in range(N_BOOT + 1)]))


def detours(cond, method, steps=500):
    lam = [l for l in lambdas(method) if load(cond, method, l, steps) is not None]
    return np.array([outcomes(cond, method, l, steps)["D"] for l in lam]).reshape(-1, N_BOOT + 1)


def selected(cond, A, B):
    lamA, EA, CA = points(cond, A); DA = np.vstack([np.zeros(N_BOOT + 1), detours(cond, A)])
    lamB, EB, CB = points(cond, B); DB = np.vstack([np.zeros(N_BOOT + 1), detours(cond, B)])
    if len(lamA) < 2 or len(lamB) < 2:
        return {"estimate": None, "available_share": 0.0, "status": "unavailable"}, (np.nan, np.nan)
    diffs, choice = [], None
    for b in range(N_BOOT + 1):
        ia, ib = select(lamA, EA, CA, DA, b), select(lamB, EB, CB, DB, b)
        if b == 0:
            choice = (float(lamA[ia]), float(lamB[ib]))
        diffs.append(CA[ia, b] - CB[ib, b])
    return summarize(np.array(diffs)), choice


def same_lambda(cond, A, B, lam, steps=500):
    a, b = outcomes(cond, A, lam, steps), outcomes(cond, B, lam, steps)
    if a is None or b is None:
        return None
    return summarize(a["C"] - b["C"]), summarize(a["E"] - b["E"])


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (len(ps) - k) * ps[i])
        adj[i] = min(1.0, running)
    return adj


def fmt(s, scale=100, unit="pp"):
    if s is None:
        return "not run"
    if s["status"] != "ok":
        e = "n/a" if s["estimate"] is None else f"{scale * s['estimate']:+.1f}"
        return f"unavailable (est. {e}, available in {s['available_share']:.0%} of replicates)"
    return f"{scale * s['estimate']:+.1f} {unit} [{scale * s['lo']:+.1f}, {scale * s['hi']:+.1f}]"


# ---------------------------------------------------------------- what ran
expected = [("none", "B1", 0.0, 500), ("none", "B1", 0.0, 1000)] + [("none", "B0", l, 500) for l in LAMBDAS]
expected += [(c, m, l, 500) for c in CONDITIONS for m in METHODS for l in lambdas(m)]
expected += [(c, m, l, 1000) for c, m, l in CHECK_1000]
missing = [r for r in expected if load(*r) is None]
results = {"n_scenes": n, "eligible": {g: len(v) for g, v in groups.items()}, "missing_runs": missing}
lines = ["# U1 results (validation, 200 scenes)", "",
         "Exploratory validation results, except the four primary tests, which are pre-specified validation tests "
         "and not a final held-out confirmation. Design: experiments/U1/DESIGN.md.", "",
         f"Eligible mirror scenes: {len(groups['floor'])} floor-contact, {len(groups['raised'])} raised "
         f"(goal not inside the footprint); {len(groups['free'])} mirror-free. Bootstrap: {N_BOOT} replicates, scenes "
         "resampled within strata.", ""]
if missing:
    lines += [f"**{len(missing)} of {len(expected)} runs missing**: results below use the runs that finished.", ""]

# ---------------------------------------------------------------- all configurations
rows = []
for cond in CONDITIONS + ["none"]:
    for m in (METHODS if cond != "none" else ["B1", "B0"]):
        for steps in [500, 1000]:
            for l in ([0.0] if m == "B1" else lambdas(m)):
                if load(cond, m, l, steps) is None:
                    continue
                row = {"condition": cond, "method": m, "lam": l, "steps": steps}
                for agg in ["weighted", "sample", "floor", "raised"]:
                    o = outcomes(cond, m, l, steps, agg)
                    row[f"C_{agg}"], row[f"E_{agg}"] = o["C"][0], o["E"][0]
                row["detour_excess"] = o["D"][0]
                r = load(cond, m, l, steps)
                row["roughness"] = np.nanmean(r["roughness"][elig])
                rows.append(row)
configs = pd.DataFrame(rows)
configs.to_csv(TABLES / "configs.csv", index=False)

# ---------------------------------------------------------------- primary tests
prim = []
for pid, hyp, cond, A, B in PRIMARY:
    s = matched_path(cond, A, B, 0.25)
    prim.append({"id": pid, "hypothesis": hyp, "condition": cond, "A": A, "B": B, **s})
ps = np.array([p.get("p", 1.0) if p["status"] == "ok" else 1.0 for p in prim])
for p, a in zip(prim, holm(ps)):
    p["p_holm"] = float(a)
results["primary"] = prim
lines += ["## Primary tests (Holm over four, family-wise 0.05)", "",
          "Collision-rate difference A - B at matched path excess 0.25 m (negative = A safer at the same path budget); "
          "weighted to the validation mix of floor-contact and raised mirrors.", "",
          "| test | hypothesis | condition | A vs B | difference [95% CI] | bootstrap mean | p | Holm p |",
          "|---|---|---|---|---|---|---|---|"]
for p in prim:
    bm = f"{100 * p['boot_mean']:+.1f}" if p["status"] == "ok" else "n/a"
    pv = f"{p['p']:.3f}" if p["status"] == "ok" else "n/a"
    lines.append(f"| {p['id']} | {p['hypothesis']} | {p['condition']} | {p['A']} vs {p['B']} | {fmt(p)} | {bm} | "
                 f"{pv} | {p['p_holm']:.3f} |")

# ---------------------------------------------------------------- exploratory matched comparisons
comp_rows = []
for cond in CONDITIONS:
    for name, A, B in EXPLORE:
        for agg in ["weighted", "sample", "floor", "raised"]:
            for e in BUDGETS:
                s = matched_path(cond, A, B, e, agg=agg)
                comp_rows.append({"condition": cond, "comparison": name, "A": A, "B": B, "mix": agg,
                                  "kind": "matched path", "budget": e, **s})
            s = matched_safety(cond, A, B, agg=agg)
            comp_rows.append({"condition": cond, "comparison": name, "A": A, "B": B, "mix": agg,
                              "kind": "matched safety (path excess at C_B1/2)", "budget": None, **s})
comps = pd.DataFrame(comp_rows)
comps.to_csv(TABLES / "comparisons.csv", index=False)

lines += ["", "## Exploratory: collision difference at matched path excess 0.25 m", "",
          "Weighted = validation mix; sample = 80:80 sample mix; floor / raised = one stratum only.", "",
          "| condition | comparison | weighted | sample | floor-contact | raised |", "|---|---|---|---|---|---|"]
for cond in CONDITIONS:
    for name, A, B in EXPLORE:
        c = comps[(comps.condition == cond) & (comps.comparison == name) & (comps.budget == 0.25)]
        cells = [fmt(c[c.mix == a].iloc[0].to_dict()) for a in ["weighted", "sample", "floor", "raised"]]
        lines.append(f"| {cond} | {name} | " + " | ".join(cells) + " |")
lines += ["", "## Exploratory: path-excess difference at matched safety (C* = half of B1's collision rate)", "",
          "| condition | comparison | difference in path excess (cm) |", "|---|---|---|"]
for cond in CONDITIONS:
    for name, A, B in EXPLORE:
        c = comps[(comps.condition == cond) & (comps.comparison == name) & (comps.mix == "weighted")
                  & comps.budget.isna()].iloc[0].to_dict()
        lines.append(f"| {cond} | {name} | {fmt(c, unit='cm')} |")

# ---------------------------------------------------------------- selected configurations and same-lambda
lines += ["", "## Exploratory: selected configurations (rule from DESIGN.md, recomputed in every replicate)", "",
          "| condition | A vs B | selected lambda (A, B) | collision difference |", "|---|---|---|---|"]
sel_rows = []
for cond in CONDITIONS:
    for _, _, c, A, B in [(0, 0, cond, a, b) for _, a, b in EXPLORE[:5]]:
        s, ch = selected(cond, A, B)
        sel_rows.append({"condition": cond, "A": A, "B": B, "lam_A": ch[0], "lam_B": ch[1], **s})
        lines.append(f"| {cond} | {A} vs {B} | {ch[0]:g}, {ch[1]:g} | {fmt(s)} |")
pd.DataFrame(sel_rows).to_csv(TABLES / "selected.csv", index=False)

same_rows = []
for cond in CONDITIONS:
    for name, A, B in EXPLORE[:5]:
        for l in LAMBDAS:
            r = same_lambda(cond, A, B, l)
            if r:
                same_rows.append({"condition": cond, "comparison": name, "lam": l,
                                  **{f"C_{k}": v for k, v in r[0].items()}, **{f"E_{k}": v for k, v in r[1].items()}})
pd.DataFrame(same_rows).to_csv(TABLES / "same_lambda.csv", index=False)

# ---------------------------------------------------------------- 500 vs 1000 steps
lines += ["", "## Exploratory: 500 vs 1000 steps (blur_2; not a convergence test)", "",
          "| lambda | method | C 500 | C 1000 | E 500 (m) | E 1000 (m) |", "|---|---|---|---|---|---|"]
disc = []
for l in [1, 3, 10]:
    for m in ["M2A@0.5", "B3D@0.05", "M2D@0.05"]:
        o5, o10 = outcomes("blur_2", m, l, 500), outcomes("blur_2", m, l, 1000)
        if o5 is None or o10 is None:
            continue
        lines.append(f"| {l} | {m} | {o5['C'][0]:.3f} | {o10['C'][0]:.3f} | {o5['E'][0]:.3f} | {o10['E'][0]:.3f} |")
lines += ["", "| lambda | A vs B | collision diff, 500 steps | collision diff, 1000 steps |", "|---|---|---|---|"]
for l in [1, 3, 10]:
    for A, B in [("M2D@0.05", "B3D@0.05"), ("M2D@0.05", "M2A@0.5")]:
        r5, r10 = same_lambda("blur_2", A, B, l, 500), same_lambda("blur_2", A, B, l, 1000)
        if r5 and r10:
            disc.append({"lam": l, "A": A, "B": B, "d500": r5[0], "d1000": r10[0]})
            lines.append(f"| {l} | {A} vs {B} | {fmt(r5[0])} | {fmt(r10[0])} |")
results["steps"] = disc
lines += ["", f"B1 collision rate (weighted): 500 steps {b1_C(500)[0]:.3f}"
          + (f", 1000 steps {b1_C(1000)[0]:.3f}" if b1[1000] is not None else "")]

# ---------------------------------------------------------------- stratification
lines += ["", "## How stratification moves the aggregate", "",
          "B1 and each method at lambda = 3: collision rate per stratum, sample-weighted (80:80) and "
          "validation-weighted (149:116).", "",
          "| condition | method | floor-contact | raised | sample | weighted |", "|---|---|---|---|---|---|"]
for cond in CONDITIONS:
    for m in METHODS:
        r = configs[(configs.condition == cond) & (configs.method == m) & (configs.lam == 3) & (configs.steps == 500)]
        if len(r):
            r = r.iloc[0]
            lines.append(f"| {cond} | {m} | {r.C_floor:.3f} | {r.C_raised:.3f} | {r.C_sample:.3f} | {r.C_weighted:.3f} |")
lines.append(f"| any | B1 | {b1_C(agg='floor')[0]:.3f} | {b1_C(agg='raised')[0]:.3f} | {b1_C(agg='sample')[0]:.3f} | "
             f"{b1_C()[0]:.3f} |")

(OUT / "summary.md").write_text("\n".join(lines) + "\n")
(OUT / "u1_results.json").write_text(json.dumps(results, indent=1, default=str))
print("\n".join(lines[:40]))

# ---------------------------------------------------------------- figures
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.6), sharey=True)
for ax, cond in zip(axes, CONDITIONS):
    for m in METHODS + ["B0"]:
        lam, E, C = points(cond, m)
        if len(lam) < 2:
            continue
        fe, fc = front(E[:, 0], C[:, 0])
        ax.plot(E[1:, 0], C[1:, 0], "o", ms=2.5, color=COLORS[m], alpha=0.5)
        ax.plot(fe, fc, "-" if m != "B0" else "--", lw=1.2, color=COLORS[m], label=m if m != "B0" else "B0 (true segment)")
    ax.plot(0, b1_C()[0], "*", color="0.3", ms=6, label="B1 (no perception)")
    ax.axvline(0.25, color="0.8", lw=0.8, zorder=0)
    ax.set_title(cond)
    ax.set_xlabel("path excess (m)")
    ax.margins(0.04)
axes[0].set_ylabel("collision rate")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.12))
fig.tight_layout()
fig.savefig(FIGS / "pareto_fronts.png")
plt.close(fig)

# paired differences at 0.25 m: primary tests and every exploratory comparison
fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.2), gridspec_kw={"width_ratios": [1, 1.2]})
ax = axes[0]
for k, p in enumerate(prim):
    y = len(prim) - k
    if p["status"] == "ok":
        ax.plot([100 * p["lo"], 100 * p["hi"]], [y, y], color="0.3", lw=1.5)
        ax.plot(100 * p["estimate"], y, "o", color="0.1", ms=4)
        ax.text(100 * p["hi"] + 0.3, y, f"Holm p {p['p_holm']:.2f}", va="center", fontsize=7)
    else:
        ax.text(0, y, "unavailable", ha="center", va="center", fontsize=7)
ax.set_yticks(range(len(prim), 0, -1), [f"{p['id']}: {p['A']} vs {p['B']}\n{p['condition']}" for p in prim])
ax.axvline(0, color="0.6", lw=0.8)
ax.set_xlabel("collision difference at 0.25 m (pp)")
ax.set_title("Primary tests")
ax = axes[1]
labels, y = [], 0
for name, A, B in EXPLORE:
    for cond in CONDITIONS:
        c = comps[(comps.condition == cond) & (comps.comparison == name) & (comps.budget == 0.25)
                  & (comps.mix == "weighted")].iloc[0]
        y -= 1
        if c.status == "ok":
            ax.plot([100 * c.lo, 100 * c.hi], [y, y], color=COLORS[A], lw=1.5)
            ax.plot(100 * c.estimate, y, "o", color=COLORS[A], ms=3)
        else:
            ax.plot(0, y, "x", color="0.6", ms=3)
        labels.append((y, f"{A} vs {B}, {cond}"))
    y -= 0.6
ax.set_yticks([l[0] for l in labels], [l[1] for l in labels], fontsize=6)
ax.axvline(0, color="0.6", lw=0.8)
ax.set_xlabel("collision difference at 0.25 m (pp)")
ax.set_title("Exploratory (x = unavailable)")
fig.tight_layout()
fig.savefig(FIGS / "paired_differences.png")
plt.close(fig)

# fronts per stratum, primary conditions
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), sharey="row")
for i, agg in enumerate(["floor", "raised"]):
    for j, cond in enumerate(["blur_2", "noise_0.05"]):
        ax = axes[i, j]
        for m in METHODS:
            lam, E, C = points(cond, m, agg=agg)
            if len(lam) < 2:
                continue
            fe, fc = front(E[:, 0], C[:, 0])
            ax.plot(E[1:, 0], C[1:, 0], "o", ms=2.5, color=COLORS[m], alpha=0.5)
            ax.plot(fe, fc, "-", lw=1.2, color=COLORS[m], label=m)
        ax.plot(0, b1_C(agg=agg)[0], "*", color="0.3", ms=6, label="B1")
        ax.set_title(f"{cond}, {'floor-contact' if agg == 'floor' else 'raised'} mirrors (n = {len(groups[agg])})")
        ax.set_xlabel("path excess (m)")
        ax.set_ylabel("collision rate")
        ax.margins(0.04)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout()
fig.savefig(FIGS / "fronts_by_stratum.png")
plt.close(fig)

# 500 vs 1000 steps
fig, ax = plt.subplots(figsize=(3.5, 2.6))
for m in ["M2A@0.5", "B3D@0.05", "M2D@0.05"]:
    for steps, mk in [(500, "o"), (1000, "s")]:
        pts = [(outcomes("blur_2", m, l, steps), l) for l in [1, 3, 10]]
        pts = [(o["E"][0], o["C"][0]) for o, l in pts if o is not None]
        if pts:
            e, c = zip(*pts)
            ax.plot(e, c, mk + ("-" if steps == 500 else ":"), color=COLORS[m], ms=3, lw=1,
                    label=f"{m}, {steps} steps")
ax.set_xlabel("path excess (m)")
ax.set_ylabel("collision rate")
ax.set_title("blur_2, lambda 1, 3, 10")
ax.legend(fontsize=6, loc="upper right")
ax.margins(0.04)
fig.tight_layout()
fig.savefig(FIGS / "steps_500_vs_1000.png")
plt.close(fig)
print("figures written")

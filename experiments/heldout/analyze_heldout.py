# Analysis of the held-out evaluation, as fixed in results/heldout_freeze/FROZEN.md. Written before any held-out run.
#   python -m experiments.heldout.analyze_heldout      -> results/heldout/{summary.md, heldout_results.json, figures/}
# Same estimator as U1 (experiments/U1/analyze_u1.py): Pareto front over lambda with the lambda = 0 point (B1),
# linear interpolation at 0.25 m of path excess, no extrapolation, 2000 bootstrap replicates resampling scenes within
# strata, unavailable if > 5% of replicates cannot be evaluated. Strata are weighted by their share of these scenes.
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.U1.u1_config import stratum

OUT = Path("results/heldout")
frozen = json.loads(Path("results/heldout_freeze/frozen.json").read_text())
LAMS = frozen["lambda_grid"]
SEL = frozen["selected_lambda"]
N_BOOT = 2000
PRIMARY = [("H1", "noise_0.05", "M2D@0.05", "B3D@0.05"), ("H2", "noise_0.05", "M2D@0.05", "B3A@0.5")]
SECONDARY = [("M2D@0.05", "B3D@0.05"), ("M2D@0.05", "B3A@0.5"), ("M2A@0.5", "B3A@0.5"), ("M2D@0.05", "M2A@0.5")]
COLORS = {"B3A@0.5": "#000000", "M2A@0.5": "#0072B2", "B3D@0.05": "#D55E00", "M2D@0.05": "#009E73", "B0": "0.55"}

scenes = Path("results/heldout_freeze/scenes.txt").read_text().split()
meta = {json.loads(l)["scene_id"]: json.loads(l) for l in open("data/metadata/test.jsonl")}
strat = np.array([stratum(meta[s]) for s in scenes])
n = len(scenes)


def run_dir(cond, method, lam):
    return OUT / "runs" / cond / method.replace("@", "_pi") / f"lam{lam:g}_steps500"


cache = {}


def load(cond, method, lam):
    key = (cond, method, lam)
    if key not in cache:
        d = run_dir(*key)
        if not (d / "summary.json").exists():
            cache[key] = None
        else:
            df = pd.read_csv(d / "per_trajectory.csv")
            cache[key] = {c: df.pivot(index="scene", columns="traj", values=c).reindex(scenes).to_numpy(float)
                          for c in ["collided", "path_length", "wide_detour"]}
            cache[key]["goal_blocked"] = df.groupby("scene").goal_blocked.first().reindex(scenes).to_numpy(bool)
    return cache[key]


b1 = load("none", "B1", 0.0)
assert b1 is not None, "B1 must be finished"
elig = (strat != "free") & ~b1["goal_blocked"]
groups = {"floor": np.where(elig & (strat == "floor"))[0], "raised": np.where(elig & (strat == "raised"))[0],
          "free": np.where(strat == "free")[0]}
rng = np.random.default_rng(20261211)
reps = {g: np.vstack([idx] + [rng.choice(idx, len(idx)) for _ in range(N_BOOT)]) for g, idx in groups.items()}


def weights(names, mix):
    W = np.zeros((N_BOOT + 1, n))
    for g in names:
        for b in range(N_BOOT + 1):
            np.add.at(W[b], reps[g][b], mix[g] / len(reps[g][b]))
    return W


n_mirror = len(groups["floor"]) + len(groups["raised"])
AGG = {"all": weights(["floor", "raised"], {g: len(groups[g]) / n_mirror for g in ["floor", "raised"]}),
       "floor": weights(["floor"], {"floor": 1.0}), "raised": weights(["raised"], {"raised": 1.0})}
W_FREE = weights(["free"], {"free": 1.0})


def outcomes(cond, method, lam, agg="all"):
    r = load(cond, method, lam)
    if r is None:
        return None
    coll = np.nan_to_num(r["collided"].mean(1))
    exc = (r["path_length"] - b1["path_length"]).mean(1)
    det = (r["wide_detour"] - b1["wide_detour"]).mean(1)
    return {"C": AGG[agg] @ coll, "E": AGG[agg] @ exc, "D": W_FREE @ det}


def points(cond, method, agg="all"):
    E, C = [np.zeros(N_BOOT + 1)], [AGG[agg] @ np.nan_to_num(b1["collided"].mean(1))]
    for l in LAMS:
        o = outcomes("none" if method == "B0" else cond, method, l, agg)
        if o is not None:
            E.append(o["E"]); C.append(o["C"])
    return np.array(E), np.array(C)


def front(E, C):
    keep, best = [], np.inf
    for i in np.argsort(E, kind="stable"):
        if C[i] < best:
            keep.append(i)
            best = C[i]
    return E[keep], C[keep]


def c_at(E, C, e_star):
    fe, fc = front(E, C)
    return np.interp(e_star, fe, fc) if fe.min() <= e_star <= fe.max() else np.nan


def summarize(diffs):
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


def matched(cond, A, B, e_star=0.25, agg="all"):
    EA, CA = points(cond, A, agg)
    EB, CB = points(cond, B, agg)
    if len(EA) < 2 or len(EB) < 2:
        return {"estimate": None, "available_share": 0.0, "status": "unavailable"}
    return summarize(np.array([c_at(EA[:, b], CA[:, b], e_star) - c_at(EB[:, b], CB[:, b], e_star)
                               for b in range(N_BOOT + 1)]))


def at_lambda(cond, A, lamA, B, lamB, key="C"):
    a, b = outcomes(cond, A, lamA), outcomes(cond, B, lamB)
    if a is None or b is None:
        return None
    return summarize(a[key] - b[key])


def holm(ps):
    order, adj, running = np.argsort(ps), np.empty(len(ps)), 0.0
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


missing = [(c, m, l) for c in ["noise_0.05", "blur_2", "clean"] for m in [frozen["methods"]["main"]] + frozen["methods"]["baselines"]
           for l in LAMS if load(c, m, l) is None] + [("none", "B0", l) for l in LAMS if load("none", "B0", l) is None]
res = {"n_scenes": n, "eligible": {g: len(v) for g, v in groups.items()}, "missing_runs": missing}
lines = ["# Held-out evaluation (test scenes, frozen configuration)", "",
         "Configuration frozen before any held-out run: results/heldout_freeze/FROZEN.md. Test scenes never used for "
         "planning before. Strata weighted by their share of these scenes.", "",
         f"Eligible mirror scenes: {len(groups['floor'])} floor-contact, {len(groups['raised'])} raised; "
         f"{len(groups['free'])} mirror-free. Bootstrap: {N_BOOT} replicates within strata.", ""]
if missing:
    lines += [f"**{len(missing)} runs missing**; results below use the finished runs only.", ""]

prim = [{"id": i, "condition": c, "A": A, "B": B, **matched(c, A, B)} for i, c, A, B in PRIMARY]
for p, a in zip(prim, holm(np.array([p.get("p", 1.0) if p["status"] == "ok" else 1.0 for p in prim]))):
    p["p_holm"] = float(a)
res["primary"] = prim
lines += ["## Primary comparisons (Holm over two)", "",
          "Collision-rate difference A - B at matched path excess 0.25 m; negative = A safer at the same path budget.", "",
          "| | condition | A vs B | difference [95% CI] | bootstrap mean | p | Holm p |", "|---|---|---|---|---|---|---|"]
for p in prim:
    ok = p["status"] == "ok"
    lines.append(f"| {p['id']} | {p['condition']} | {p['A']} vs {p['B']} | {fmt(p)} | "
                 f"{100 * p['boot_mean']:+.1f} | {p['p']:.3f} | {p['p_holm']:.3f} |" if ok else
                 f"| {p['id']} | {p['condition']} | {p['A']} vs {p['B']} | {fmt(p)} | n/a | n/a | {p['p_holm']:.3f} |")

lines += ["", "## Secondary: matched path excess 0.25 m and frozen lambdas", "",
          "Frozen lambda = the value picked by the U1 rule on validation (no reselection on test).", "",
          "| condition | A vs B | at 0.25 m, all | floor-contact | raised | at frozen lambdas |", "|---|---|---|---|---|---|"]
sec = []
for cond in ["noise_0.05", "blur_2", "clean"]:
    for A, B in SECONDARY:
        s = {agg: matched(cond, A, B, agg=agg) for agg in ["all", "floor", "raised"]}
        f = at_lambda(cond, A, SEL[cond][A], B, SEL[cond][B])
        sec.append({"condition": cond, "A": A, "B": B, **{f"matched_{k}": v for k, v in s.items()}, "frozen_lambda": f})
        lines.append(f"| {cond} | {A} vs {B} | {fmt(s['all'])} | {fmt(s['floor'])} | {fmt(s['raised'])} | "
                     f"{fmt(f)} (lambda {SEL[cond][A]:g} vs {SEL[cond][B]:g}) |")
res["secondary"] = sec

lines += ["", "## All configurations", "", "| condition | method | lambda | collision rate | floor-contact | raised | "
          "path excess (m) | wide-detour excess, mirror-free |", "|---|---|---|---|---|---|---|---|"]
rows = []
for cond in ["noise_0.05", "blur_2", "clean", "none"]:
    for m in ([frozen["methods"]["main"]] + frozen["methods"]["baselines"] if cond != "none" else ["B0"]):
        for l in LAMS:
            o = outcomes(cond, m, l)
            if o is None:
                continue
            of, orr = outcomes(cond, m, l, "floor"), outcomes(cond, m, l, "raised")
            rows.append({"condition": cond, "method": m, "lam": l, "C": o["C"][0], "C_floor": of["C"][0],
                         "C_raised": orr["C"][0], "E": o["E"][0], "D": o["D"][0]})
            lines.append(f"| {cond} | {m} | {l:g} | {o['C'][0]:.3f} | {of['C'][0]:.3f} | {orr['C'][0]:.3f} | "
                         f"{o['E'][0]:.3f} | {o['D'][0]:+.3f} |")
cb1 = AGG["all"][0] @ np.nan_to_num(b1["collided"].mean(1))
lines.append(f"| any | B1 | 0 | {cb1:.3f} | | | 0 | 0 |")
pd.DataFrame(rows).to_csv(OUT / "configs.csv", index=False)

(OUT / "summary.md").write_text("\n".join(lines) + "\n")
(OUT / "heldout_results.json").write_text(json.dumps(res, indent=1, default=str))
print("\n".join(lines))

(OUT / "figures").mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "legend.frameon": False, "axes.titlelocation": "left"})
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
for ax, cond in zip(axes, ["noise_0.05", "blur_2", "clean"]):
    for m in [frozen["methods"]["main"]] + frozen["methods"]["baselines"] + ["B0"]:
        E, C = points(cond, m)
        if len(E) < 2:
            continue
        fe, fc = front(E[:, 0], C[:, 0])
        ax.plot(E[1:, 0], C[1:, 0], "o", ms=2.5, color=COLORS[m], alpha=0.5)
        ax.plot(fe, fc, "--" if m == "B0" else "-", lw=1.2, color=COLORS[m], label="B0 (true segment)" if m == "B0" else m)
    ax.plot(0, cb1, "*", color="0.3", ms=6, label="B1 (no perception)")
    ax.axvline(0.25, color="0.8", lw=0.8, zorder=0)
    ax.set_title(f"{cond} (test)")
    ax.set_xlabel("path excess (m)")
    ax.margins(0.04)
axes[0].set_ylabel("collision rate")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.14))
fig.tight_layout()
fig.savefig(OUT / "figures" / "heldout_fronts.png")
plt.close(fig)
print("figure written")

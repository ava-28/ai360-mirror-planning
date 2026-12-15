# Analysis of the ablation, as fixed in experiments/U1_ablation/DESIGN.md.
#   python -m experiments.U1_ablation.analyze      -> results/U1_ablation/{ablation.json, per_scene.csv}
import json

import numpy as np
import pandas as pd

from experiments.U1_ablation.common import ARMS, BINARY_WINS, FIVE, LAMBDAS, OUT, U1, eligible, seed_of, segment, strata
from experiments.U1_ablation.run_ablation import jobs, path_of
from trajectory_planner import guidance as seg
from trajectory_planner import trajectory as tr

N_BOOT, BUDGET = 2000, 0.25
missing = [j for j in jobs() if not path_of(j).exists()]
if missing:
    raise SystemExit(f"{len(missing)} runs are missing")


def measure(job):
    kind, s, a, lam, steps, seed = job
    t = np.load(path_of(job)).astype(float)
    base = np.load(path_of((kind, s, "none", 0, steps, seed))).astype(float)
    hit = seg.min_clearance(t, *segment(s)) < seg.ROBOT_RADIUS
    step = np.linalg.norm(np.diff(t, axis=1), axis=-1).max(1)
    rough = np.linalg.norm(t[:, 2:] - 2 * t[:, 1:-1] + t[:, :-2], axis=-1).mean(1)
    return {"kind": kind, "scene": s, "stratum": strata[s], "arm": a, "lam": lam, "steps": steps, "seed": seed, "collision": hit.mean(),
            "extra_path": (tr.path_length(t) - tr.path_length(base)).mean(), "longest_step": step.mean(), "stretched": (step >= 0.20).mean(),
            "stretched_collision": (hit & (step >= 0.20)).mean(), "roughness": rough.mean(), "displacement": np.linalg.norm(t - base, axis=-1).mean()}


d = pd.DataFrame([measure(j) for j in jobs()])
d.to_csv(OUT / "per_scene.csv", index=False)
m = d[d.kind == "main"]
FLOOR = np.array([i for i, s in enumerate(eligible) if strata[s] == "floor"])
RAISED = np.array([i for i, s in enumerate(eligible) if strata[s] == "raised"])


def grid(col, arm, lam):
    return m[(m.arm == arm) & (m.lam == lam)].set_index("scene")[col].reindex(eligible).to_numpy()


C = {a: np.array([grid("collision", "none", 0)] + [grid("collision", a, l) for l in LAMBDAS]) for a in ARMS}
E = {a: np.array([np.zeros(len(eligible))] + [grid("extra_path", a, l) for l in LAMBDAS]) for a in ARMS}


def weights(f, r):
    w = np.zeros(len(eligible))
    np.add.at(w, f, 149 / 265 / len(f))
    np.add.at(w, r, 116 / 265 / len(r))
    return w


def at_budget(a, w):
    c, e = C[a] @ w, E[a] @ w
    fe, fc = [], []
    for i in np.argsort(e, kind="stable"):
        if not fc or c[i] < fc[-1]:
            fe.append(e[i])
            fc.append(c[i])
    return np.interp(BUDGET, fe, fc) if fe[0] <= BUDGET <= fe[-1] else np.nan


rng = np.random.default_rng(1207)
draws = [(FLOOR, RAISED)] + [(rng.choice(FLOOR, len(FLOOR)), rng.choice(RAISED, len(RAISED))) for _ in range(N_BOOT)]
W = [weights(*x) for x in draws]
rate = {"matched": {a: np.array([at_budget(a, w) for w in W]) for a in ARMS}, "lambda 1": {a: np.array([C[a][2] @ w for w in W]) for a in ARMS}}
extra1 = {a: np.array([E[a][2] @ w for w in W]) for a in ARMS}


def show(x, scale=100):
    b = x[1:][np.isfinite(x[1:])]
    return {"estimate": scale * x[0], "lo": scale * np.percentile(b, 2.5), "hi": scale * np.percentile(b, 97.5), "available": float(np.isfinite(x[1:]).mean())}


PAIRS = [("low_muted", "binary"), ("uniform", "binary"), ("probabilistic", "binary"), ("high_muted", "binary"), ("low_muted", "uniform"),
         ("low_muted", "probabilistic"), ("probabilistic", "uniform"), ("low_muted", "high_muted")]
res = {"rates": {k: {a: show(v[a]) for a in ARMS} for k, v in rate.items()}, "extra_path_lambda1": {a: show(extra1[a]) for a in ARMS},
       "differences": {k: [{"A": a, "B": b, **show(v[a] - v[b])} for a, b in PAIRS] for k, v in rate.items()}, "share_explained": {}}
for k, v in rate.items():
    for a in ["low_muted", "uniform", "high_muted"]:
        res["share_explained"][f"{k}, {a}"] = show((v["binary"] - v[a]) / (v["binary"] - v["probabilistic"]))
res["points"] = [{"arm": a, "lam": l, "collision": 100 * C[a][i + 1] @ W[0], "extra_path": E[a][i + 1] @ W[0]} for a in ARMS for i, l in enumerate(LAMBDAS)]
res["scene_counts_lambda1"] = {f"{a} vs {b}": [int((C[a][2] < C[b][2] - 1e-9).sum()), int((C[a][2] > C[b][2] + 1e-9).sum())] for a, b in PAIRS}
drop = [i for i, s in enumerate(eligible) if s in FIVE]
f2, r2 = np.setdiff1d(FLOOR, drop), np.setdiff1d(RAISED, drop)
rng = np.random.default_rng(1207)
W2 = [weights(f2, r2)] + [weights(rng.choice(f2, len(f2)), rng.choice(r2, len(r2))) for _ in range(N_BOOT)]
x = {a: np.array([at_budget(a, w) for w in W2]) for a in ARMS}
res["without_five"] = [{"A": a, "B": b, **show(x[a] - x[b])} for a, b in PAIRS]

# deformation at lambda 1
res["deformation"] = [{"arm": a, **{c: float(grid(c, a, 1) @ W[0]) for c in ["extra_path", "longest_step", "stretched", "stretched_collision", "roughness", "displacement"]}} for a in ARMS]
res["collided_paths_lambda1"] = {a: {"collided": int(round(16 * grid("collision", a, 1).sum())), "stretched": int(round(16 * grid("stretched_collision", a, 1).sum()))} for a in ARMS}

# gradients on the same states
g = pd.read_csv(OUT / "gradients.csv").set_index("scene")
on = g.norm_binary > 1e-6
safe = np.sign(g.hit_left - g.hit_right)
use = (g.hit_left - g.hit_right).abs() > 0.15
res["gradient"] = []
for a in ARMS:
    p = g[f"push_{a}"] * safe
    b = g.push_binary * safe
    act = use & (p.abs() > 0.5)
    res["gradient"].append({"arm": a, "norm_ratio": float((g[f"norm_{a}"] / g.norm_binary)[on].median()), "mean_norm": float(g[f"norm_{a}"][on].mean()),
                            "cos_binary": float(g[f"cos_{a}_binary"][on].median()), "cos_probabilistic": float(g[f"cos_{a}_probabilistic"][on].median()),
                            "active": int(act.sum()), "safe_side": int((p[act] > 0).sum()), "turned_safe": int((use & (b < 0) & (p > 0)).sum()), "turned_wrong": int((use & (b > 0) & (p < 0)).sum())})
res["alpha"] = {"median": float(g.alpha[on].median()), "above_1": int((g.alpha > 1 + 1e-9).sum()), "scenes_with_push": int(on.sum())}

# the ten scenes
ten = []
for s in FIVE + BINARY_WINS:
    i = eligible.index(s)
    row = {"scene": s, "group": "influential" if s in FIVE else "binary wins", "none": C["binary"][0][i], "alpha": g.alpha[s], **{a: C[a][2][i] for a in ARMS}}
    c = d[(d.kind == "check") & (d.scene == s)]
    for a in ARMS:
        row[f"{a}_1000"] = float(c[(c.arm == a) & (c.steps == 1000)].collision.iloc[0])
        row[f"{a}_seeds"] = [float(v) for v in c[(c.arm == a) & (c.steps == 500)].sort_values("seed").collision]
    ten.append(row)
res["ten"] = ten

# do the binary and probabilistic arms repeat U1 (which ran on macOS)?
rep = {}
for a, name in [("binary", "B3D"), ("probabilistic", "M2D")]:
    x = []
    for l in LAMBDAS:
        u = pd.read_csv(U1 / f"runs/noise_0.05/{name}_pi0.05/lam{l:g}_steps500/per_scene.csv").set_index("scene").collision_rate.reindex(eligible).to_numpy()
        x.append(np.abs(u - grid("collision", a, l)))
    x = np.array(x)
    rep[a] = {"runs": int(x.size), "same": int((x < 1e-9).sum()), "largest": float(x.max())}
res["repeat_of_U1"] = rep
(OUT / "ablation.json").write_text(json.dumps(res, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v)))
print(json.dumps(res, indent=None, default=lambda v: v.item() if hasattr(v, "item") else str(v)).replace('}, {', '},\n {').replace('], "', '],\n"').replace('}, "', '},\n"'))

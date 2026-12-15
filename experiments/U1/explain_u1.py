# Why probability weighting helps in U1 (exploratory, after U1). Run after push_u1, map_only_u1 and efficiency_u1.
#   python -m experiments.U1.explain_u1
# Only reads finished U1 runs. Writes results/U1/explain/explain.json, scene_contributions.csv, columns.csv and
# results/U1/figures/{mechanism, sensitivity}.png
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from experiments.U1.u1_config import LAMBDAS, LOGITS, OUT, stratum, t_fit, val_rows
from geometry.projection.camera import Camera
from geometry.projection.floor_projection import P_MAX, column_points, decoupled_columns, sigmoid, support_level
from trajectory_planner import guidance as seg

EX = OUT / "explain"
MAIN = ["noise_0.05", "blur_2"]
COLORS = {"noise_0.05": "#0072B2", "blur_2": "#D55E00", "clean": "0.5"}
scenes = (OUT / "scenes.txt").read_text().split()
meta = {r["scene_id"]: r for r in val_rows()}
strat = np.array([stratum(meta[s]) for s in scenes])
res = {}


def load(cond, m, lam):
    d = pd.read_csv(OUT / "runs" / cond / m.replace("@", "_pi") / f"lam{lam:g}_steps500" / "per_trajectory.csv")
    g = d.groupby("scene")
    return g.collided.mean().reindex(scenes).to_numpy(), g.path_length.mean().reindex(scenes).to_numpy(), g.goal_blocked.first().reindex(scenes).to_numpy(bool)


c0, p0, blocked = load("none", "B1", 0)
elig = (strat != "free") & ~blocked
FLOOR, RAISED = np.where(elig & (strat == "floor"))[0], np.where(elig & (strat == "raised"))[0]
cache = {}


def curves(cond, m):
    # collision rate and path excess per lambda and scene, lambda = 0 first
    if (cond, m) not in cache:
        runs = [load(cond, m, l) for l in LAMBDAS]
        cache[cond, m] = (np.nan_to_num(np.array([c0] + [r[0] for r in runs])), np.array([p0] + [r[1] for r in runs]) - p0)
    return cache[cond, m]


def scene_weights(f, r):
    w = np.zeros(len(scenes))
    np.add.at(w, f, 149 / 265 / len(f))
    np.add.at(w, r, 116 / 265 / len(r))
    return w


def lam_weights(cond, m, w, budget=0.25):
    # how the U1 front mixes lambdas at the path budget (same rule as analyze_u1)
    C, E = curves(cond, m)
    c, e = C @ w, E @ w
    keep, best = [], np.inf
    for i in np.argsort(e, kind="stable"):
        if c[i] < best:
            keep.append(i)
            best = c[i]
    if not e[keep[0]] <= budget <= e[keep[-1]]:
        return None
    k = min(np.searchsorted(e[keep], budget, side="right") - 1, len(keep) - 2)
    t = (budget - e[keep[k]]) / (e[keep[k + 1]] - e[keep[k]])
    out = np.zeros(len(c))
    out[keep[k]], out[keep[k + 1]] = 1 - t, t
    return out


def effect(cond, A, B, f, r):
    w = scene_weights(f, r)
    a, b = lam_weights(cond, A, w), lam_weights(cond, B, w)
    return np.nan if a is None or b is None else (a @ curves(cond, A)[0] - b @ curves(cond, B)[0]) @ w


def interval(cond, A, B, drop=(), n=2000):
    f, r = [np.array([i for i in g if i not in set(drop)]) for g in (FLOOR, RAISED)]
    rng = np.random.default_rng(20261207)
    x = np.array([effect(cond, A, B, rng.choice(f, len(f)), rng.choice(r, len(r))) for _ in range(n)])
    return {"estimate": 100 * effect(cond, A, B, f, r), "lo": 100 * np.nanpercentile(x, 2.5), "hi": 100 * np.nanpercentile(x, 97.5),
            "available": float(np.isfinite(x).mean())}


# ------------------------------------------------------------- 1. which scenes make the difference
w = scene_weights(FLOOR, RAISED)


def contributions(cond, A, B):
    return 100 * (lam_weights(cond, A, w) @ curves(cond, A)[0] - lam_weights(cond, B, w) @ curves(cond, B)[0]) * w


rows = []
for cond in MAIN:
    d = contributions(cond, "M2D@0.05", "B3D@0.05")
    for i in np.where(elig)[0]:
        rows.append({"condition": cond, "scene": scenes[i], "stratum": strat[i], "contribution_pp": d[i]})
contrib = pd.DataFrame(rows)
contrib.to_csv(EX / "scene_contributions.csv", index=False)
d = contributions("noise_0.05", "M2D@0.05", "B3D@0.05")
order = np.argsort(d)
top5, bottom5 = list(order[:5]), list(order[-5:])
share = {"matched path 0.25 m": d[top5].sum() / d.sum()}
for k, l in enumerate(LAMBDAS, 1):
    dl = (curves("noise_0.05", "M2D@0.05")[0][k] - curves("noise_0.05", "B3D@0.05")[0][k]) * w
    share[f"lambda {l:g}"] = np.sort(dl)[:5].sum() / dl.sum()
four = {m: load("noise_0.05", m, 1)[0] for m in ["B3A@0.5", "M2A@0.5", "B3D@0.05", "M2D@0.05"]}
res["five"] = [{"scene": scenes[i], "stratum": strat[i], "contribution_pp": d[i], "B1": c0[i], **{m: four[m][i] for m in four}} for i in top5]
res["binary_better"] = [{"scene": scenes[i], "stratum": strat[i], "contribution_pp": d[i], "B1": c0[i], **{m: four[m][i] for m in four}} for i in bottom5[::-1]]
res["top5_share"] = share

# ------------------------------------------------------------- 2. sensitivity
sens = []
for cond in MAIN:
    for A, B in [("M2D@0.05", "B3D@0.05"), ("M2D@0.05", "B3A@0.5"), ("M2A@0.5", "B3A@0.5")]:
        dd = contributions(cond, A, B)
        o = np.argsort(dd)
        sens.append({"condition": cond, "A": A, "B": B, "better": int((dd < -1e-9).sum()), "worse": int((dd > 1e-9).sum()),
                     "unchanged": int(elig.sum() - (abs(dd) > 1e-9).sum()), "all": interval(cond, A, B),
                     "without_five": interval(cond, A, B, top5), "without_own_top5": interval(cond, A, B, o[:5]),
                     "without_5_best_5_worst": interval(cond, A, B, list(o[:5]) + list(o[-5:]))})
res["sensitivity"] = sens
rng = np.random.default_rng(3)
diff = []
for _ in range(2000):
    f, r = rng.choice(FLOOR, len(FLOOR)), rng.choice(RAISED, len(RAISED))
    diff.append(100 * (effect("noise_0.05", "M2D@0.05", "B3D@0.05", f, r) - effect("blur_2", "M2D@0.05", "B3D@0.05", f, r)))
res["noise_minus_blur"] = {"estimate": sens[0]["all"]["estimate"] - sens[3]["all"]["estimate"], "lo": np.nanpercentile(diff, 2.5), "hi": np.nanpercentile(diff, 97.5)}

# ------------------------------------------------------------- 3. what low confidence means under each corruption
T = t_fit()
LO, HI = support_level(T, 0.05), support_level(T, 0.5)
shifts = json.loads((OUT / "geometry" / "decoupled_offsets.json").read_text())["conditions"]
crow, found = [], []
for cond in ["clean"] + MAIN:
    index = {s: i for i, s in enumerate((LOGITS / cond / "val_ids.txt").read_text().split())}
    L = np.load(LOGITS / cond / "val_logits.npy", mmap_mode="r")
    for i in np.where(elig)[0]:
        s = scenes[i]
        l = np.asarray(L[index[s]], np.float32)
        ok, rw, top, info = decoupled_columns(l, LO, HI, shifts[cond]["fallback_shift"])
        cols, pts = column_points(ok, rw, Camera.from_metadata(meta[s]["camera"]))
        real = (np.array(Image.open(f"data/masks/val/{s}.png")) > 127).any(0)
        for u in cols:
            crow.append({"condition": cond, "scene": s, "column": int(u), "p": float(sigmoid(top[u] / T)), "real": bool(real[u])})
cols = pd.DataFrame(crow)
cols.to_csv(EX / "columns.csv", index=False)
BINS = [0.0499, 0.2, 0.5, 0.9, 0.99, 1.0001]
cols["bin"] = pd.cut(cols.p, BINS, labels=["0.05-0.2", "0.2-0.5", "0.5-0.9", "0.9-0.99", "0.99-1"])
rel = cols.groupby(["condition", "bin"], observed=True).agg(n=("p", "size"), mean_p=("p", "mean"), real=("real", "mean")).reset_index()
res["reliability"] = rel.to_dict("records")
low = cols[cols.p < 0.5].groupby("condition").real.agg(["size", "mean"])
res["low_columns_real"] = {c: {"n": int(low.loc[c, "size"]), "share_real": float(low.loc[c, "mean"])} for c in low.index}
for cond in MAIN:
    g = pd.read_csv(OUT / "runs" / cond / "M2D_pi0.05/lam1_steps500/columns.csv").set_index("scene").reindex(scenes)
    for i in np.where(elig)[0]:
        n_cells, n_half = g.n_cells.iloc[i], g.n_columns.iloc[i]
        found.append({"condition": cond, "i": i, "kind": "nothing" if not n_cells > 0 else "confident" if n_half > 0 else "faint only"})
found = pd.DataFrame(found)
kinds = []
for cond in MAIN:
    dd = contributions(cond, "M2D@0.05", "B3D@0.05")
    cm = (lam_weights(cond, "M2D@0.05", w) @ curves(cond, "M2D@0.05")[0]) * w
    for k in ["confident", "faint only", "nothing"]:
        i = found[(found.condition == cond) & (found.kind == k)].i.to_numpy()
        kinds.append({"condition": cond, "kind": k, "scenes": len(i), "effect_pp": dd[i].sum(), "share_of_collisions": cm[i].sum() / cm.sum()})
res["detection_kinds"] = kinds

# ------------------------------------------------------------- 4. sideways push before the route is chosen
push = []
for cond in ["clean"] + MAIN:
    g = pd.read_csv(EX / f"push_{cond}.csv").set_index("scene")
    safe = np.sign(g.hit_left - g.hit_right)                     # +1: right is the safer side
    use = (g.hit_left - g.hit_right).abs() > 0.15                # scenes where one side is clearly safer
    for tag, A, B in [("A", "M2A@0.5", "B3A@0.5"), ("D", "M2D@0.05", "B3D@0.05")]:
        b, m = [(g[f"{k}{tag}_near"] + g[f"{k}{tag}_far"]) * safe for k in ("B3", "M2")]
        dc = pd.Series(load(cond, A, 1)[0] - load(cond, B, 1)[0], index=scenes).reindex(g.index)
        to_safe, to_wrong = use & (b < 0) & (m > 0), use & (b > 0) & (m < 0)
        rest = use & ~to_safe & ~to_wrong
        r = {"condition": cond, "support": tag, "scenes": int(use.sum()), "to_safe": int(to_safe.sum()), "to_wrong": int(to_wrong.sum()),
             "dC_to_safe": 100 * dc[to_safe].mean(), "dC_rest": 100 * dc[rest].mean(), "which": list(g.index[to_safe])}
        for k, f in [("B3", b), ("M2", m)]:
            on = use & (f.abs() > 0.5)
            r[f"{k}_active"], r[f"{k}_safe"] = int(on.sum()), int((f[on] > 0).sum())
        for q in ["p_lt_0.5", "p_0.5_0.9", "p_ge_0.9"]:
            fb, fm = (g[f"B3{tag}_{q}"] * safe)[use], (g[f"M2{tag}_{q}"] * safe)[use]
            r[f"right_{q}"], r[f"wrong_{q}"] = fb[fb > 0].sum(), -fb[fb < 0].sum()
            r[f"kept_{q}"] = fm.abs().sum() / fb.abs().sum() if fb.abs().sum() > 0 else np.nan
        push.append(r)
res["push"] = push
g = pd.read_csv(EX / "push_noise_0.05.csv").set_index("scene")
safe = np.sign(g.hit_left - g.hit_right)
for row in res["five"]:
    s = row["scene"]
    for k in ("B3D", "M2D"):
        row[f"{k}_push_p_ge_0.9"] = g.loc[s, f"{k}_p_ge_0.9"] * safe[s]
        row[f"{k}_push_p_lt_0.9"] = (g.loc[s, f"{k}_p_lt_0.5"] + g.loc[s, f"{k}_p_0.5_0.9"]) * safe[s]

# ------------------------------------------------------------- 5. maps without the sampler, stretched paths
mo = []
for cond in ["clean"] + MAIN:
    g = pd.read_csv(EX / f"map_only_{cond}.csv")
    for tag in "AD":
        x = 100 * (g["M2" + tag] - g["B3" + tag]).to_numpy()
        f, r = np.where(g.stratum == "floor")[0], np.where(g.stratum == "raised")[0]
        rng = np.random.default_rng(0)
        mean = lambda a, b: 149 / 265 * x[a].mean() + 116 / 265 * x[b].mean()
        boot = [mean(rng.choice(f, len(f)), rng.choice(r, len(r))) for _ in range(2000)]
        mo.append({"condition": cond, "support": tag, "B3": 100 * g["B3" + tag].mean(), "M2": 100 * g["M2" + tag].mean(), "diff": mean(f, r),
                   "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5)})
res["map_only"] = mo
stretch = []
for cond in MAIN:
    for m in ["B3A@0.5", "M2A@0.5", "B3D@0.05", "M2D@0.05"]:
        Z = np.load(OUT / "runs" / cond / m.replace("@", "_pi") / "lam1_steps500/trajectories.npz")
        hit, step = [], []
        for i in np.where(elig)[0]:
            t = Z[f"{scenes[i]}/{m}"].astype(float)
            hit += list(seg.min_clearance(t, *np.array(meta[scenes[i]]["mirror"]["floor_segment"])) < seg.ROBOT_RADIUS)
            step += list(np.linalg.norm(np.diff(t, axis=1), axis=-1).max(1))
        hit, step = np.array(hit), np.array(step)
        # a path counts as stretched if some step between waypoints is at least 0.20 m (unguided: 0.11 m is typical)
        stretch.append({"condition": cond, "method": m, "collided": int(hit.sum()),
                        **{f"stretched_{q}": int((hit & (step >= q)).sum()) for q in [0.16, 0.18, 0.20, 0.25]},
                        "safe_stretched_share": float((step[~hit] >= 0.20).mean())})
res["stretch"] = stretch
ck = pd.concat([pd.read_csv(EX / f"replay_check_{k}.csv") for k in range(4)])
res["replay"] = {"runs": len(ck), "same_rate": int((abs(ck.replayed - ck.logged) < 1e-9).sum()), "largest_rate_change": float(abs(ck.replayed - ck.logged).max()),
                 "unstable": sorted(ck[ck.largest_gap_m > 1].scene.unique())}
(EX / "explain.json").write_text(json.dumps(res, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v)))

# ------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left",
                     "savefig.dpi": 250, "savefig.bbox": "tight"})
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
ax = axes[0]
p = np.linspace(0.001, P_MAX, 2000)
ax.plot(p, np.log1p(-p) / np.log1p(-P_MAX), color="#009E73", lw=2)
ax.axhline(1, color="#D55E00", lw=2)
ax.text(0.03, 0.94, "binary", color="#D55E00", va="top")
ax.text(0.62, 0.30, "probabilistic", color="#009E73", ha="right")
for q in [0.5, 0.9]:
    v = np.log1p(-q) / np.log1p(-P_MAX)
    ax.plot(q, v, "o", color="#009E73", ms=5)
    ax.text(q - 0.03, v + 0.05, f"{v:.0%}", ha="right", fontsize=8)
ax.set_xlabel("detector confidence p of a floor cell")
ax.set_ylabel("push of the cell (binary = 1)")
ax.set_title("Weighting mutes cells below 0.9")
ax.margins(0.04)
ax = axes[1]
ax.plot([0, 1], [0, 1], color="0.8", lw=1)
for cond, name in [("noise_0.05", "noise"), ("blur_2", "blur")]:
    x = rel[rel.condition == cond]
    ax.plot(x.mean_p, x.real, "o-", color=COLORS[cond], ms=4, label=name)
ax.set_xlabel("detector confidence p of an image column")
ax.set_ylabel("share that really contain the mirror")
ax.set_title("Faint columns are mostly real under blur")
ax.legend(loc="lower right")
ax.margins(0.04)
ax = axes[2]
r = [x for x in push if x["condition"] == "noise_0.05" and x["support"] == "D"][0]
for k, (q, name) in enumerate([("p_lt_0.5", "p < 0.5"), ("p_0.5_0.9", "0.5 to 0.9"), ("p_ge_0.9", "p ≥ 0.9")]):
    tot = r[f"right_{q}"] + r[f"wrong_{q}"]
    ax.barh(k, r[f"right_{q}"] / tot, color="#0072B2", height=0.55)
    ax.barh(k, r[f"wrong_{q}"] / tot, left=r[f"right_{q}"] / tot, color="#E69F00", height=0.55)
    ax.text(1.03, k, f"{r[f'kept_{q}']:.0%} kept", va="center", fontsize=8)
ax.set_yticks(range(3), ["p < 0.5", "0.5 to 0.9", "p ≥ 0.9"])
ax.set_xlim(0, 1)
ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
ax.set_xlabel("share of binary sideways push (noise)")
ax.set_title("Low-confidence cells push both ways", pad=20)
ax.text(0, 1.03, "toward safe side", color="#0072B2", transform=ax.transAxes, fontsize=8)
ax.text(1, 1.03, "toward riskier side", color="#B87A00", transform=ax.transAxes, fontsize=8, ha="right")
fig.tight_layout(w_pad=2.5)
fig.savefig(OUT / "figures" / "mechanism.png")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.0), sharex=True, sharey=True)
keys = [("all", "all 154 scenes"), ("without_five", "without the five scenes"), ("without_5_best_5_worst", "without 5 best and 5 worst")]
for ax, cond, name in zip(axes, MAIN, ["noise", "blur"]):
    for j, (A, B, col, lab) in enumerate([("M2D@0.05", "B3D@0.05", "#009E73", "vs binary, 0.05 cutoff (main test)"), ("M2D@0.05", "B3A@0.5", "#000000", "vs binary, 0.5 cutoff")]):
        x = [v for v in sens if v["condition"] == cond and v["A"] == A and v["B"] == B][0]
        for k, (key, _) in enumerate(keys):
            y = len(keys) - k + (0.14 if j == 0 else -0.14)
            ax.plot([x[key]["lo"], x[key]["hi"]], [y, y], color=col, lw=1.5)
            ax.plot(x[key]["estimate"], y, "o", color=col, ms=5, label=lab if k == 0 else None)
    ax.axvline(0, color="0.7", lw=0.8, zorder=0)
    ax.set_title(name)
    ax.set_xlabel("collision difference (percentage points)")
    ax.set_ylim(0.5, 3.6)
axes[0].set_yticks([3, 2, 1], [k[1] for k in keys])
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.1))
fig.tight_layout()
fig.savefig(OUT / "figures" / "sensitivity.png")
plt.close(fig)
print(json.dumps({k: v for k, v in res.items() if k not in ("reliability",)}, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v)))

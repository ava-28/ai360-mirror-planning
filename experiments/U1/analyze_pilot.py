# Analysis of the U1 pilot, following experiments/U1/DESIGN.md (exploratory: no confirmatory claims).
#   python -m experiments.U1.analyze_pilot
# Reads results/U1_pilot/runs/**/per_trajectory.csv and the saved audit logits; writes
# results/U1_pilot/{summary.md, pilot.json} and results/U1_pilot/figures/*.png|pdf

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from geometry.projection.camera import Camera
from geometry.projection.floor_projection import (CELL, GRID_MIN, N_CELLS, sigmoid, support_level,
                                                  supported_columns, supported_map)
from perception.corruptions import corrupt
from trajectory_planner import guidance as seg_cost
from trajectory_planner import trajectory as tr

OUT = Path("results/U1_pilot")
FIGS = OUT / "figures"
LOGITS = Path("outputs/audit_seed0")
CONDITIONS = ["clean", "noise_0.05", "blur_2", "blur_4"]
METHODS = ["B3A@0.5", "M2A@0.5", "M1A@0.5", "B3A@0.05", "M2A@0.05"]
LAMBDAS = [0.3, 1, 3, 10]
BUDGETS = [0.10, 0.25, 0.50]
COMPARISONS = [("H1a", "M2A@0.5", "B3A@0.5"), ("H1a", "M2A@0.05", "B3A@0.05"),
               ("H1b", "M2A@0.05", "M2A@0.5"), ("H1b", "B3A@0.05", "B3A@0.5"),
               ("secondary", "M1A@0.5", "M2A@0.5")]
N_BOOT = 2000
rng = np.random.default_rng(0)

scenes = (OUT / "scenes.txt").read_text().split()
meta = {}
with open("data/metadata/val.jsonl") as f:
    for line in f:
        r = json.loads(line)
        meta[r["scene_id"]] = r
T_fit = json.loads(Path("results/E1/e1_metrics.json").read_text())["seed0"]["temperature"]


def run_dir(cond, method, lam, steps=500):
    return OUT / "runs" / cond / method.replace("@", "_pi") / f"lam{lam:g}_steps{steps}"


def load_run(path):
    """Per-scene means from per_trajectory.csv, in scene-list order."""
    by_scene = defaultdict(list)
    with open(path / "per_trajectory.csv") as f:
        for r in csv.DictReader(f):
            by_scene[r["scene"]].append(r)
    out = {}
    for key in ["collided", "clearance", "success", "path_length", "roughness", "wide_detour", "seconds_per_trajectory"]:
        vals = []
        for s in scenes:
            v = [float(r[key]) for r in by_scene[s] if r[key] != ""]
            vals.append(np.mean(v) if v else np.nan)
        out[key] = np.array(vals)
    out["batch_seconds"] = np.array([float(by_scene[s][0]["batch_seconds"]) for s in scenes])
    out["goal_blocked"] = np.array([by_scene[s][0]["goal_blocked"] == "True" for s in scenes])
    return out


mirror = np.array([meta[s]["has_mirror"] for s in scenes])
floor = np.array([meta[s]["has_mirror"] and meta[s]["mirror"]["bottom_z"] == 0 for s in scenes])
raised = mirror & ~floor
runs = {}
for cond in CONDITIONS:
    for m in METHODS:
        for lam in LAMBDAS:
            runs[(cond, m, lam, 500)] = load_run(run_dir(cond, m, lam))
for lam in LAMBDAS:
    for m in ["B0", "B2"]:
        runs[("clean", m, lam, 500)] = load_run(run_dir("clean", m, lam))
for m in ["B3A@0.5", "M2A@0.5", "M2A@0.05"]:
    for lam in [1, 3]:
        runs[("blur_2", m, lam, 1000)] = load_run(run_dir("blur_2", m, lam, 1000))
b1_runs = {500: load_run(run_dir("none", "B1", 0.0)), 1000: load_run(run_dir("none", "B1", 0.0, 1000))}
b1 = b1_runs[500]
# same rule as run_e2: scenes whose goal lies inside the mirror footprint are left out of collision numbers
eligible = mirror & ~b1["goal_blocked"]


def point(r, idx=None, steps=500):
    """(path excess over B1 at the same step count, collision rate) on eligible mirror scenes,
    optionally on resampled scene indices."""
    sel = np.where(eligible)[0] if idx is None else idx
    excess = r["path_length"][sel] - b1_runs[steps]["path_length"][sel]
    return float(np.mean(excess)), float(np.mean(r["collided"][sel]))


def front(points):
    pts = sorted(points)
    keep = [p for p in pts if not any(q[0] <= p[0] and q[1] <= p[1] and q != p for q in pts)]
    return sorted(keep)


def at_budget(fr, e):
    xs = [p[0] for p in fr]
    if not fr or e < xs[0] or e > xs[-1]:
        return None
    return float(np.interp(e, xs, [p[1] for p in fr]))


def matched(cond, a, b, e, idx=None):
    fa = front([point(runs[(cond, a, lam, 500)], idx) for lam in LAMBDAS])
    fb = front([point(runs[(cond, b, lam, 500)], idx) for lam in LAMBDAS])
    ca, cb = at_budget(fa, e), at_budget(fb, e)
    return None if ca is None or cb is None else ca - cb


# ---- per-configuration table ----
def summarize(r, steps=500):
    b1 = b1_runs[steps]
    e = np.where(eligible)[0]
    free = np.where(~mirror)[0]
    return {"collision": float(r["collided"][e].mean()), "floor": float(r["collided"][floor & eligible].mean()),
            "raised": float(r["collided"][raised & eligible].mean()),
            "path_excess": float((r["path_length"][e] - b1["path_length"][e]).mean()),
            "min_clearance": float(np.nanmedian(r["clearance"][e])), "roughness": float(r["roughness"].mean()),
            "success": float(r["success"][e].mean()),
            "detour_excess_free": float((r["wide_detour"][free] - b1["wide_detour"][free]).mean()),
            "path_excess_free": float((r["path_length"][free] - b1["path_length"][free]).mean()),
            "sec_per_scene": float(r["batch_seconds"].mean())}


table = {f"{c}|{m}|{lam}|{st}": summarize(r, st) for (c, m, lam, st), r in runs.items()}
table["none|B1|0|500"] = summarize(b1)
table["none|B1|0|1000"] = summarize(b1_runs[1000], 1000)

# ---- perception on the pilot scenes ----
def perception(cond):
    L = np.load(LOGITS / cond / "val_logits.npy", mmap_mode="r")
    ids = (LOGITS / cond / "val_ids.txt").read_text().split()
    res = {"uncertain_mirror_px": [], "support_recall_0.5": [], "support_recall_0.05": [],
           "phantom_images_0.5": [], "phantom_images_0.05": [], "extra_cols_0.5": [], "extra_cols_0.05": []}
    for s in scenes:
        l = np.asarray(L[ids.index(s)], dtype=np.float32)
        gt = np.array(Image.open(f"data/masks/val/{s}.png")) > 127
        q = sigmoid(l / T_fit)
        gt_cols = gt.any(axis=0)
        for pi_s in ["0.5", "0.05"]:
            ok, _, _ = supported_columns(l, support_level(T_fit, float(pi_s)))
            if gt.any():
                res[f"support_recall_{pi_s}"].append((ok & gt_cols).sum() / gt_cols.sum())
                res[f"extra_cols_{pi_s}"].append(int((ok & ~gt_cols).sum()))
            else:
                res[f"phantom_images_{pi_s}"].append(float(ok.any()))
        if gt.any():
            mq = q[gt]
            res["uncertain_mirror_px"].append(float(((mq > 0.05) & (mq < 0.95)).mean()))
    return {k: float(np.mean(v)) for k, v in res.items()}


percep = {c: perception(c) for c in CONDITIONS}

# ---- matched-path-length comparisons with scene-clustered paired bootstrap ----
elig_idx = np.where(eligible)[0]
boot_idx = [rng.choice(elig_idx, len(elig_idx)) for _ in range(N_BOOT)]
comparisons = []
for hyp, a, b in COMPARISONS:
    for cond in CONDITIONS:
        for e in BUDGETS:
            est = matched(cond, a, b, e)
            reps = [matched(cond, a, b, e, idx) for idx in boot_idx]
            reps = np.array([x for x in reps if x is not None])
            comparisons.append({"hypothesis": hyp, "a": a, "b": b, "condition": cond, "budget": e, "diff": est,
                                "ci": [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))] if len(reps) > 100 else None,
                                "defined_in": len(reps) / N_BOOT})

# same-lambda paired differences (descriptive)
same_lambda = []
for hyp, a, b in COMPARISONS:
    for cond in CONDITIONS:
        for lam in LAMBDAS:
            ra, rb = runs[(cond, a, lam, 500)], runs[(cond, b, lam, 500)]
            d = ra["collided"][elig_idx] - rb["collided"][elig_idx]
            reps = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)]
            same_lambda.append({"hypothesis": hyp, "a": a, "b": b, "condition": cond, "lam": lam, "diff": float(d.mean()),
                                "ci": [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))],
                                "path_diff": float((ra["path_length"][elig_idx] - rb["path_length"][elig_idx]).mean())})

# discretization check
disc = []
for lam in [1, 3]:
    for steps in [500, 1000]:
        disc.append({"lam": lam, "steps": steps, **{m: point(runs[("blur_2", m, lam, steps)], steps=steps)
                                                    for m in ["B3A@0.5", "M2A@0.5", "M2A@0.05"]}})

(OUT / "pilot.json").write_text(json.dumps({"scenes": scenes, "eligible_mirror_scenes": int(eligible.sum()),
                                            "table": table, "perception": percep, "matched": comparisons,
                                            "same_lambda": same_lambda, "discretization": disc}, indent=1))

# ---- markdown ----
lines = ["# U1 pilot (exploratory)", "",
         f"{len(scenes)} validation scenes ({int(floor.sum())} floor contact, {int(raised.sum())} raised, "
         f"{int((~mirror).sum())} mirror-free; {int(eligible.sum())} mirror scenes eligible for collisions), "
         "16 trajectories per scene, 500 steps, T = T_fit = %.3f, seeds paired across all runs. " % T_fit +
         "Intervals: scene-clustered paired bootstrap, unadjusted, exploratory only.", "",
         "## Perception on the pilot scenes", "",
         "| condition | uncertain mirror px | support recall 0.5 / 0.05 | phantom images 0.5 / 0.05 | extra columns per mirror image 0.5 / 0.05 |",
         "|---|---|---|---|---|"]
for c in CONDITIONS:
    p = percep[c]
    lines.append(f"| {c} | {p['uncertain_mirror_px']:.3f} | {p['support_recall_0.5']:.3f} / {p['support_recall_0.05']:.3f} | "
                 f"{p['phantom_images_0.5']:.3f} / {p['phantom_images_0.05']:.3f} | {p['extra_cols_0.5']:.2f} / {p['extra_cols_0.05']:.2f} |")
lines += ["", "## All configurations", "",
          "| condition | method | lambda | collision | floor | raised | path excess (m) | median clearance (m) | roughness | success | detour excess, no mirror | s / scene |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for st in ["500", "1000"]:
    b = table[f"none|B1|0|{st}"]
    lines.append(f"| -{'' if st == '500' else ' (1000 steps)'} | B1 | 0 | {b['collision']:.3f} | {b['floor']:.3f} | {b['raised']:.3f} | 0 | {b['min_clearance']:.3f} | "
                 f"{b['roughness']:.4f} | {b['success']:.3f} | 0 | {b['sec_per_scene']:.2f} |")
for key, s in table.items():
    c, m, lam, st = key.split("|")
    if m == "B1":
        continue
    lines.append(f"| {c}{'' if st == '500' else ' (' + st + ' steps)'} | {m} | {lam} | {s['collision']:.3f} | {s['floor']:.3f} | "
                 f"{s['raised']:.3f} | {s['path_excess']:+.3f} | {s['min_clearance']:.3f} | {s['roughness']:.4f} | "
                 f"{s['success']:.3f} | {s['detour_excess_free']:+.3f} | {s['sec_per_scene']:.2f} |")
lines += ["", "## Matched path-length comparisons (collision difference A - B on the Pareto fronts)", "",
          "Blank = budget outside the observed range of one of the fronts (not extrapolated). "
          "Caution: with 4 lambda points per front the interpolated difference is not a smooth function of the data, "
          "and several percentile intervals put the point estimate at (or past) their edge. Treat these intervals as "
          "rough; the full U1 should use a denser lambda grid.", "",
          "| hypothesis | A - B | condition | E* = 0.10 m | E* = 0.25 m | E* = 0.50 m |", "|---|---|---|---|---|---|"]
for hyp, a, b_ in COMPARISONS:
    for cond in CONDITIONS:
        cells = []
        for e in BUDGETS:
            r = next(x for x in comparisons if x["a"] == a and x["b"] == b_ and x["condition"] == cond and x["budget"] == e)
            if r["diff"] is None:
                cells.append("")
            else:
                ci = f" [{100 * r['ci'][0]:+.1f}, {100 * r['ci'][1]:+.1f}]" if r["ci"] else " [n/a]"
                cells.append(f"{100 * r['diff']:+.1f} pp{ci}")
        lines.append(f"| {hyp} | {a} - {b_} | {cond} | " + " | ".join(cells) + " |")
lines += ["", "## Discretization check (blur_2): (path excess m, collision rate)", "",
          "| lambda | steps | B3A@0.5 | M2A@0.5 | M2A@0.05 |", "|---|---|---|---|---|"]
for d in disc:
    lines.append(f"| {d['lam']} | {d['steps']} | " + " | ".join(f"({d[m][0]:+.3f}, {d[m][1]:.3f})" for m in ["B3A@0.5", "M2A@0.5", "M2A@0.05"]) + " |")
(OUT / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# ---- figures ----
FIGS.mkdir(parents=True, exist_ok=True)
colors = {"B3A@0.5": "C3", "M2A@0.5": "C0", "M1A@0.5": "C2", "B3A@0.05": "C1", "M2A@0.05": "C4"}

fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(5 * len(CONDITIONS), 4.4), sharey=True)
for ax, cond in zip(axes, CONDITIONS):
    for m in METHODS:
        pts = [point(runs[(cond, m, lam, 500)]) for lam in LAMBDAS]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=colors[m], label=m, alpha=0.85)
        for lam, p in zip(LAMBDAS, pts):
            ax.annotate(f"{lam:g}", p, fontsize=6, color=colors[m], xytext=(2, 2), textcoords="offset points")
    if cond == "clean":
        for m, mk in [("B0", "k^"), ("B2", "ks")]:
            pts = [point(runs[("clean", m, lam, 500)]) for lam in LAMBDAS]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], mk + "--", ms=4, label=f"{m} (reference)")
    ax.plot(0, point(b1)[1], "k*", ms=10, label="B1")
    ax.set_title(f"{cond}  (uncertain mirror px {percep[cond]['uncertain_mirror_px']:.2f}, "
                 f"recall@0.5 {percep[cond]['support_recall_0.5']:.2f})", fontsize=8)
    ax.set_xlabel("path excess over B1 (m), mirror scenes")
    ax.axvline(0.25, color="grey", lw=0.6, ls=":")
axes[0].set_ylabel("collision rate")
axes[0].legend(fontsize=7)
fig.suptitle("U1 pilot: collision vs path cost, one point per lambda (numbers), 24 validation scenes", fontsize=9)
fig.tight_layout()
for ext in ["png", "pdf"]:
    fig.savefig(FIGS / f"pareto.{ext}", dpi=130)
plt.close(fig)

# effect vs uncertainty at the 0.25 m budget
fig, ax = plt.subplots(figsize=(7, 4.2))
xs = [percep[c]["uncertain_mirror_px"] for c in CONDITIONS]
for k, (hyp, a, b_) in enumerate(COMPARISONS):
    ys, lo, hi, xx = [], [], [], []
    for x, cond in zip(xs, CONDITIONS):
        r = next(r for r in comparisons if r["a"] == a and r["b"] == b_ and r["condition"] == cond and r["budget"] == 0.25)
        if r["diff"] is not None and r["ci"]:
            xx.append(x + 0.002 * k); ys.append(r["diff"]); lo.append(r["ci"][0]); hi.append(r["ci"][1])
    line, = ax.plot(xx, ys, "o", label=f"{hyp}: {a} - {b_}")
    ax.vlines(xx, lo, hi, color=line.get_color())
for x, cond in zip(xs, CONDITIONS):
    ax.annotate(cond, (x, ax.get_ylim()[0]), fontsize=7, rotation=90, va="bottom")
ax.axhline(0, color="k", lw=0.7)
ax.set_xlabel("share of true mirror pixels with 0.05 < q < 0.95 (pilot scenes)")
ax.set_ylabel("collision difference at 0.25 m path budget")
ax.legend(fontsize=7)
ax.set_title("exploratory: matched-path collision differences vs perception uncertainty", fontsize=9)
fig.tight_layout()
for ext in ["png", "pdf"]:
    fig.savefig(FIGS / f"effect_vs_uncertainty.{ext}", dpi=130)
plt.close(fig)


def floor_panel(ax, p, s, title):
    extent = [GRID_MIN, GRID_MIN + N_CELLS * CELL] * 2
    ax.imshow(p, origin="lower", extent=extent, cmap="magma", vmin=0, vmax=1)
    if meta[s]["mirror"]:
        (a0, a1), (b0, b1_) = meta[s]["mirror"]["floor_segment"]
        ax.plot([a0, b0], [a1, b1_], color="cyan", lw=1.5)
    ax.plot(*tr.START, "go", ms=4)
    ax.plot(*tr.GOAL, "w*", ms=7)
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2, 3.2)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=7)


# pick scenes: the first floor-contact and first raised pilot scene (fixed), plus the mirror scene where
# M2A@0.5 and B3A@0.5 differ most at lambda = 1 under blur_2 (chosen to illustrate a difference)
gap = np.abs(runs[("blur_2", "M2A@0.5", 1, 500)]["collided"] - runs[("blur_2", "B3A@0.5", 1, 500)]["collided"])
gap[~eligible] = -1
show = [scenes[int(np.argmax(floor))], scenes[int(np.argmax(raised))], scenes[int(np.argmax(gap))]]
for s in show:
    k = scenes.index(s)
    cam = Camera.from_metadata(meta[s]["camera"])
    rgb = np.asarray(Image.open(f"data/rgb/val/{s}.png"), dtype=np.float32) / 255
    val_ids = (LOGITS / "clean" / "val_ids.txt").read_text().split()
    seed = val_ids.index(s)          # the audit seeds noise by the image's position in the val split
    cols = ["input", "P(mirror) @T_fit", "floor map B3A@0.5", "floor map M2A@0.5", "floor map M2A@0.05",
            "B3A@0.5, lam 1", "M2A@0.5, lam 1", "M1A@0.5, lam 1", "M2A@0.05, lam 1"]
    fig, axes = plt.subplots(len(CONDITIONS), len(cols), figsize=(2.3 * len(cols), 2.5 * len(CONDITIONS)))
    for i, cond in enumerate(CONDITIONS):
        l = np.asarray(np.load(LOGITS / cond / "val_logits.npy", mmap_mode="r")[seed], dtype=np.float32)
        axes[i, 0].imshow(corrupt(rgb, cond, seed))
        axes[i, 0].set_title(f"{cond}\n{s}", fontsize=7)
        axes[i, 1].imshow(sigmoid(l / T_fit), cmap="magma", vmin=0, vmax=1)
        axes[i, 1].set_title(cols[1], fontsize=7)
        maps = {}
        for j, (name, pi_s, hard) in enumerate([("B3A@0.5", 0.5, True), ("M2A@0.5", 0.5, False), ("M2A@0.05", 0.05, False)]):
            p, sup = supported_map(l, cam, T_fit, support_level(T_fit, pi_s), hard=hard)
            maps[name] = p
            floor_panel(axes[i, 2 + j], p, s, f"{cols[2 + j]}\ncells {int(sup.sum())}, mean p {p[sup].mean() if sup.any() else 0:.2f}")
        maps["M1A@0.5"] = maps["M2A@0.5"]
        for j, m in enumerate(["B3A@0.5", "M2A@0.5", "M1A@0.5", "M2A@0.05"]):
            ax = axes[i, 5 + j]
            floor_panel(ax, maps[m], s, cols[5 + j])
            tau = np.load(run_dir(cond, m, 1) / "trajectories.npz")[f"{s}/{m}"]
            if meta[s]["mirror"]:
                hit = seg_cost.min_clearance(tau, *np.array(meta[s]["mirror"]["floor_segment"])) < seg_cost.ROBOT_RADIUS
            else:
                hit = np.zeros(len(tau), bool)
            ax.plot(tau[~hit, :, 0].T, tau[~hit, :, 1].T, color="lime", lw=0.6, alpha=0.7)
            ax.plot(tau[hit, :, 0].T, tau[hit, :, 1].T, color="red", lw=0.8, alpha=0.9)
            ax.set_title(f"{cols[5 + j]}\n{int(hit.sum())}/16 collide", fontsize=7)
    for ax in axes[:, :2].flat:
        ax.axis("off")
    kind = "floor contact" if floor[k] else ("raised" if raised[k] else "no mirror")
    fig.suptitle(f"{s} ({kind}): same image, logits, seeds for every method. Cyan = true mirror, red = colliding "
                 "trajectories, green = safe.", fontsize=9)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(FIGS / f"scene_{s}.{ext}", dpi=110)
    plt.close(fig)
print("figures:", sorted(p.name for p in FIGS.glob("*.png")))

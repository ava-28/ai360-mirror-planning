# Summary tables and figures for the planning runs.
#   python -m experiments.collect_planning
#
# Each sweep (E3, E4, E5) ran on the first 100 test scenes. Its reference configuration
# (lambda = 1, T x 1, 200 steps) is taken from E2 main restricted to exactly those scenes,
# which used the same sampler seeds (scene i -> seed i). E2 main itself covers 200 scenes,
# so its overall numbers must not be compared with the sweeps directly.
#
# Writes results/planning_summary.md and results/figures/planning/*.png|pdf.
# Raw per_scene.csv files are only read.

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES = Path("results")
FIGS = RES / "figures" / "planning"
rng = np.random.default_rng(0)


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def summarize(rows, method, scenes=None):
    mine = [r for r in rows if r["method"] == method and (scenes is None or r["scene"] in scenes)]
    mir = [r for r in mine if r["has_mirror"] == "True" and r["goal_blocked"] == "False"]
    free = [r for r in mine if r["has_mirror"] == "False"]
    coll = np.array([float(r["collision_rate"]) for r in mir])
    boot = coll[rng.integers(0, len(coll), (5000, len(coll)))].mean(1)

    def avg(rs, col):
        return float(np.mean([float(r[col]) for r in rs])) if rs else float("nan")

    return {"n_mirror": len(mir), "n_free": len(free), "collision": coll.mean(),
            "ci": (np.percentile(boot, 2.5), np.percentile(boot, 97.5)),
            "floor": avg([r for r in mir if float(r["bottom_z"]) == 0], "collision_rate"),
            "raised": avg([r for r in mir if float(r["bottom_z"]) > 0], "collision_rate"),
            "path_mirror": avg(mir, "path_length"), "path_free": avg(free, "path_length"),
            "wide_free": avg(free, "wide_detour_rate")}


HEADER = ("| setting | method | mirror / free scenes | collision rate [95% CI] | floor contact | raised | "
          "path, mirror (m) | path, no mirror (m) | wide detours, no mirror |")


def row(name, method, s):
    return (f"| {name} | {method} | {s['n_mirror']} / {s['n_free']} | {s['collision']:.3f} [{s['ci'][0]:.3f}, {s['ci'][1]:.3f}] | "
            f"{s['floor']:.3f} | {s['raised']:.3f} | {s['path_mirror']:.3f} | {s['path_free']:.3f} | {s['wide_free']:.3f} |")


main = load(RES / "E2_main" / "per_scene.csv")
lines = ["# Planning results (matched comparisons)", "",
         "**Correction (Dec 7).** An earlier version of this file compared each sweep with E2 main over 200 scenes, "
         "while the sweeps used only the first 100. That made the temperature sweep look as if every multiplier "
         "other than x1 lowered collisions (about 7% vs 10.6%), and floor-contact collisions look like they vanished away "
         "from x1. On matched scenes there is no such effect: M2 at T x 1 has 6.8% collisions and 0.0% floor-contact "
         "collisions on the same 100 scenes. The earlier reading that changing the temperature reduces collisions is "
         "retracted. The drop in wide detours on mirror-free scenes at T x 2 and x 4 is real in the data but comes from an "
         "artifact of the floor projection (a spurious low-probability band near the start), not from better calibration; "
         "see the Phase 1 audit. Paired statistics: results/tables/paired_E2.md and paired_sweeps.md.", "",
         "Confidence intervals here are per configuration (scenes resampled, 16 trajectories per scene kept together). "
         "For differences between configurations use the paired tables.", "",
         "## E2 main comparison (200 test scenes, lambda = 1, T = T_fitted, 200 steps)", "", HEADER,
         "|---|---|---|---|---|---|---|---|---|"]
for m in ["B1", "B0", "B2", "B3", "M1", "M2", "M2zs"]:
    lines.append(row("E2 main", m, summarize(main, m)))
lines.append("")

sweeps = [("E3 guidance scale (first 100 test scenes)", "E3_guidance", "lambda_", ["M2", "B3"], "lambda", 1.0),
          ("E4 temperature multiplier, T = scale x T_fitted (first 100 test scenes)", "E4_temperature", "scale_", ["M2"], "scale", 1.0),
          ("E5 sampler steps (first 100 test scenes)", "E5_sampling", "steps_", ["M2", "B2"], "steps", 200.0)]
curves = {}
for title, folder, prefix, methods, label, ref_value in sweeps:
    runs = sorted((RES / folder).glob(prefix + "*"), key=lambda p: float(p.name[len(prefix):]))
    scenes = {r["scene"] for r in load(runs[0] / "per_scene.csv")}
    lines += [f"## {title}", "", HEADER, "|---|---|---|---|---|---|---|---|---|"]
    points = {m: [] for m in methods}
    for m in methods:
        points[m].append((ref_value, summarize(main, m, scenes)))
    for run in runs:
        rows = load(run / "per_scene.csv")
        for m in methods:
            points[m].append((float(run.name[len(prefix):]), summarize(rows, m)))
    for m in methods:
        for value, s in sorted(points[m], key=lambda x: x[0]):
            tag = f"{label} = {value:g}" + (" (reference, from E2 rows)" if value == ref_value else "")
            lines.append(row(tag, m, s))
    lines.append("")
    curves[folder] = {m: sorted(points[m], key=lambda x: x[0]) for m in methods}

(RES / "planning_summary.md").write_text("\n".join(lines))
print("\n".join(lines))

# figures (matched scenes only)
FIGS.mkdir(parents=True, exist_ok=True)


def errbars(ax, pts, key, color, label):
    x = [v for v, _ in pts]
    y = [s[key] for _, s in pts]
    if key == "collision":
        lo = [s["collision"] - s["ci"][0] for _, s in pts]
        hi = [s["ci"][1] - s["collision"] for _, s in pts]
        ax.errorbar(x, y, yerr=[lo, hi], marker="o", capsize=3, color=color, label=label)
    else:
        ax.plot(x, y, marker="o", color=color, label=label)


specs = [("E3_guidance", "guidance scale $\\lambda$", [("collision", "collision rate"), ("path_mirror", "mean path length, mirror scenes (m)")], "E3_guidance_scale"),
         ("E4_temperature", "temperature multiplier ($T / T_{fit}$)", [("collision", "collision rate"), ("wide_free", "wide-detour rate, mirror-free scenes")], "E4_temperature"),
         ("E5_sampling", "Euler-Maruyama steps", [("collision", "collision rate"), ("path_free", "mean path length, mirror-free scenes (m)")], "E5_steps")]
for folder, xlabel, panels, name in specs:
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.8))
    for ax, (key, ylabel) in zip(axes, panels):
        for i, (m, pts) in enumerate(curves[folder].items()):
            errbars(ax, pts, key, f"C{i}", m)
        ax.set_xscale("log")
        values = [v for v, _ in next(iter(curves[folder].values()))]
        ax.minorticks_off()
        ax.set_xticks(values)
        ax.set_xticklabels([f"{v:g}" for v in values])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        if key == "path_free" and folder == "E5_sampling":
            ax.set_yscale("log")
        if key == "wide_free" and folder == "E4_temperature":
            ax.set_title("drop at x2, x4 comes from a projection artifact, not calibration", fontsize=8)
    fig.suptitle("first 100 test scenes; reference point taken from E2 on the same scenes and seeds", fontsize=9)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(FIGS / f"{name}.{ext}", dpi=150)
    plt.close(fig)
print("figures saved to", FIGS)

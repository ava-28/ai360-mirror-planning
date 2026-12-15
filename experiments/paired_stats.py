# Paired, scene-clustered bootstrap comparisons from existing per_scene.csv files.
#   python -m experiments.paired_stats
#
# Every method in a run used the same scenes, and scene i always used sampler seed i,
# so methods can be compared scene by scene. Each scene contributes the mean over its
# 16 trajectories; we resample scenes (not trajectories), with the same resampled
# scenes for both methods, so the 16 trajectories of a scene stay together.
#
# Writes results/tables/paired_E2.md, results/tables/paired_sweeps.md and paired_stats.json

import csv
import json
from pathlib import Path

import numpy as np

RES = Path("results")
B = 10000
rng = np.random.default_rng(0)


def load(path):
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[(r["scene"], r["method"])] = r
    return rows


def subsets(rows, method, scenes):
    mir = [s for s in scenes if rows[(s, method)]["has_mirror"] == "True" and rows[(s, method)]["goal_blocked"] == "False"]
    return {
        "collision": mir,
        "collision_floor_contact": [s for s in mir if float(rows[(s, method)]["bottom_z"]) == 0],
        "collision_raised": [s for s in mir if float(rows[(s, method)]["bottom_z"]) > 0],
        "path_mirror": mir,
        "path_free": [s for s in scenes if rows[(s, method)]["has_mirror"] == "False"],
        "wide_detour_free": [s for s in scenes if rows[(s, method)]["has_mirror"] == "False"],
    }


COLUMN = {"collision": "collision_rate", "collision_floor_contact": "collision_rate",
          "collision_raised": "collision_rate", "path_mirror": "path_length",
          "path_free": "path_length", "wide_detour_free": "wide_detour_rate"}


def compare(rows_a, ma, rows_b, mb, scenes):
    """a minus b, paired by scene."""
    out = {}
    for metric, chosen in subsets(rows_a, ma, scenes).items():
        col = COLUMN[metric]
        a = np.array([float(rows_a[(s, ma)][col]) for s in chosen])
        b = np.array([float(rows_b[(s, mb)][col]) for s in chosen])
        idx = rng.integers(0, len(a), (B, len(a)))
        boot_a, boot_b = a[idx].mean(1), b[idx].mean(1)
        diff = boot_a - boot_b
        r = {"n_scenes": len(a), "a": a.mean(), "b": b.mean(), "diff": a.mean() - b.mean(),
             "diff_ci": [np.percentile(diff, 2.5), np.percentile(diff, 97.5)]}
        if metric.startswith("collision") and b.mean() > 0:
            rel = 1 - boot_a / np.where(boot_b > 0, boot_b, np.nan)
            r["rel_reduction"] = 1 - a.mean() / b.mean()
            r["rel_reduction_ci"] = [np.nanpercentile(rel, 2.5), np.nanpercentile(rel, 97.5)]
        r["supported"] = bool(r["diff_ci"][0] > 0 or r["diff_ci"][1] < 0)
        out[metric] = {k: (float(v) if isinstance(v, (float, np.floating)) else
                           [float(x) for x in v] if isinstance(v, list) else v) for k, v in r.items()}
    return out


def fmt(r, pct=False):
    if pct:
        s = f"{100 * r['diff']:+.1f} pp [{100 * r['diff_ci'][0]:+.1f}, {100 * r['diff_ci'][1]:+.1f}]"
    else:
        s = f"{r['diff']:+.3f} [{r['diff_ci'][0]:+.3f}, {r['diff_ci'][1]:+.3f}]"
    return s + (" *" if r["supported"] else "")


def table(title, comps):
    lines = [f"## {title}", "",
             "| comparison | collision (all), unadjusted 95% CI | relative reduction | floor contact | raised | path, mirror scenes (m) | path, no mirror (m) | wide detours, no mirror |",
             "|---|---|---|---|---|---|---|---|"]
    for name, c in comps.items():
        rr = c["collision"].get("rel_reduction")
        rel = (f"{100 * rr:.0f}% [{100 * c['collision']['rel_reduction_ci'][0]:.0f}, "
               f"{100 * c['collision']['rel_reduction_ci'][1]:.0f}]") if rr is not None else "n/a"
        lines.append(f"| {name} | {fmt(c['collision'], True)} | {rel} | {fmt(c['collision_floor_contact'], True)} | "
                     f"{fmt(c['collision_raised'], True)} | {fmt(c['path_mirror'])} | {fmt(c['path_free'])} | "
                     f"{fmt(c['wide_detour_free'], True)} |")
    return lines + [""]


results = {}
main = load(RES / "E2_main" / "per_scene.csv")
main_scenes = sorted({s for s, _ in main})
comps = {f"M2 - {m}": compare(main, "M2", main, m, main_scenes) for m in ["B1", "B0", "B2", "B3", "M1", "M2zs"]}
results["E2_main"] = comps
n_mir = comps["M2 - B1"]["collision"]["n_scenes"]
n_free = comps["M2 - B1"]["path_free"]["n_scenes"]
lines = ["# Paired comparisons, E2 main", "",
         "**All intervals are unadjusted for multiple comparisons.** "
         f"Scene-clustered paired bootstrap ({B} resamples of scenes, percentile 95% CI). "
         f"{n_mir} mirror scenes (goal not inside the footprint), {n_free} mirror-free scenes, 16 trajectories per scene, "
         "lambda = 1, 200 steps, detector seed 0. Differences are M2 minus the other method: negative collision "
         "differences favour M2. pp = percentage points. * = 95% CI excludes 0. Relative reduction = 1 - mean(M2) / mean(other). "
         "There are 6 comparisons x 6 metrics here and no correction (e.g. Bonferroni) is applied, so a * is evidence at "
         "the nominal 95% level for that single comparison only; treat * results near the CI edge with care.", ""]
lines += table("M2 versus each method", comps)
(RES / "tables").mkdir(exist_ok=True)
(RES / "tables" / "paired_E2.md").write_text("\n".join(lines))
print("\n".join(lines))

# sweeps: each configuration against the reference configuration on the same 100 scenes.
# The reference rows come from E2 main: same scenes, same seeds (scene i -> seed i).
sweep_lines = ["# Paired comparisons, sweeps against the matched reference", "",
               "Each sweep ran on the first 100 test scenes. The reference (lambda = 1, T = T_fitted, 200 steps) is taken "
               "from E2 main restricted to exactly those scenes, which used the same sampler seeds. Differences are "
               "configuration minus reference. E5 changes the number of steps, so its noise sequence differs from the "
               "reference after the first draw; pairing there is by scene only. * = 95% CI excludes 0. "
               "**All intervals are unadjusted for multiple comparisons** (44 comparisons x 6 metrics).", ""]
groups = [("E3 guidance scale", "E3_guidance", "lambda_", ["M2", "B3"], "lambda = 1"),
          ("E4 temperature multiplier", "E4_temperature", "scale_", ["M2"], "T x 1"),
          ("E5 sampler steps", "E5_sampling", "steps_", ["M2", "B2"], "200 steps")]
for title, folder, prefix, methods, ref_name in groups:
    runs = sorted((RES / folder).glob(prefix + "*"), key=lambda p: float(p.name[len(prefix):]))
    comps = {}
    for run in runs:
        rows = load(run / "per_scene.csv")
        scenes = sorted({s for s, _ in rows})
        for m in methods:
            comps[f"{m}: {run.name} - {ref_name}"] = compare(rows, m, main, m, scenes)
    results[folder] = comps
    sweep_lines += table(title, comps)
(RES / "tables" / "paired_sweeps.md").write_text("\n".join(sweep_lines))
(RES / "tables" / "paired_stats.json").write_text(json.dumps(results, indent=1))
print("\n".join(sweep_lines))

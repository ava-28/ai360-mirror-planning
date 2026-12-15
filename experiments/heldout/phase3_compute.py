# Phase 3, part 4: computational budget of candidate confirmatory designs, from the actual held-out logs.
#   python -m experiments.heldout.phase3_compute -> results/heldout/phase3_power_design/{compute_budget.csv, compute_inputs.json}
# Measured: per-scene process-seconds (batch_seconds in per_trajectory.csv) by condition, method and scene type,
# with 4 concurrent processes on the MacBook (Apple M5 Pro, 18 cores, 24 GB), and storage per scene and run.
# NOT measured (assumptions, given as ranges): scaling beyond 4 processes, memory per process, scene rendering,
# detector inference time.
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.heldout import phase3_lib as L

P3 = Path("results/heldout/phase3_power_design")
MIRROR_RATE = 494 / 1000          # test split (generator present_prob 0.5)
ELIGIBLE_RATE = 283 / 294         # goal not inside the mirror footprint, held-out mirror scenes
FREE_CONTROLS = 200
ASSUME = {"render_s_per_scene": (0.05, 0.5), "detector_s_per_image": (0.05, 0.3),
          "parallel_efficiency": {1: (1.0, 1.0), 4: (1.0, 1.0), 8: (0.6, 0.95), 12: (0.45, 0.85)},
          "memory_gb_per_process": (0.5, 1.5)}


def measured():
    rows = []
    for c in L.CONDS:
        for m in L.METHODS:
            for l in L.LAMS:
                df = pd.read_csv(L.run_dir(c, m, l) / "per_trajectory.csv")
                g = df.groupby("scene").agg(bs=("batch_seconds", "first"), hm=("has_mirror", "first"))
                d = L.run_dir(c, m, l)
                size = sum(f.stat().st_size for f in d.iterdir())
                rows.append({"condition": c, "method": m, "lam": l, "s_mirror": g[g.hm].bs.mean(), "s_free": g[~g.hm].bs.mean(),
                             "bytes_per_scene": size / len(g)})
    df = pd.read_csv(L.run_dir("none", "B1", 0.0) / "per_trajectory.csv")
    b1 = df.groupby("scene").batch_seconds.first().mean()
    return pd.DataFrame(rows), float(b1)


def design_cost(name, n_elig, runs, meas, b1, note, detector_seeds=1):
    """runs: list of (condition, method) at one lambda each (lambda = 1 unless the list holds (cond, method, lam))."""
    n_mirror = n_elig / ELIGIBLE_RATE
    n_total = n_mirror / MIRROR_RATE                      # scenes to generate to obtain n_elig eligible mirror scenes
    n_free_run = FREE_CONTROLS
    lo = hi = cen = 0.0
    for r in runs:
        c, m = r[:2]
        sub = meas[(meas.condition == c) & (meas.method == m)]
        lo += n_mirror * sub.s_mirror.min() + n_free_run * sub.s_free.min()
        hi += n_mirror * sub.s_mirror.max() + n_free_run * sub.s_free.max()
        cen += n_mirror * sub.s_mirror.median() + n_free_run * sub.s_free.median()
    lo, cen, hi = [(v + (n_mirror + n_free_run) * b1) * detector_seeds for v in (lo, cen, hi)]
    conds = sorted({r[0] for r in runs})
    det_lo = (n_mirror + n_free_run) * len(conds) * detector_seeds * ASSUME["detector_s_per_image"][0]
    det_hi = (n_mirror + n_free_run) * len(conds) * detector_seeds * ASSUME["detector_s_per_image"][1]
    ren_lo, ren_hi = n_total * np.array(ASSUME["render_s_per_scene"])
    bytes_run = meas.bytes_per_scene.median()
    storage = ((n_mirror + n_free_run) * (len(runs) + 1) * detector_seeds * bytes_run
               + (n_mirror + n_free_run) * len(conds) * detector_seeds * 256 * 256 * 2   # float16 logits
               + n_total * 70e3)                                                          # rgb + mask png
    out = {"design": name, "eligible_mirror_scenes": int(n_elig), "mirror_scenes": int(np.ceil(n_mirror)),
           "scenes_to_generate": int(np.ceil(n_total)), "mirror_free_controls_run": n_free_run, "planning_runs": len(runs),
           "detector_seeds": detector_seeds, "planning_cpu_h_low": lo / 3600, "planning_cpu_h_central": cen / 3600,
           "planning_cpu_h_high": hi / 3600, "detector_cpu_h_range": f"{det_lo / 3600:.2f}-{det_hi / 3600:.2f} (assumed)",
           "render_cpu_h_range": f"{ren_lo / 3600:.2f}-{ren_hi / 3600:.2f} (assumed)", "storage_gb": storage / 1e9, "note": note}
    for p, (elo, ehi) in ASSUME["parallel_efficiency"].items():
        out[f"wall_h_{p}proc"] = f"{cen / 3600 / (p * ehi):.1f}-{hi / 3600 / (p * elo):.1f}"
    out["peak_memory_gb_4proc"] = f"{4 * ASSUME['memory_gb_per_process'][0]:.0f}-{4 * ASSUME['memory_gb_per_process'][1]:.0f} (assumed)"
    return out


def main():
    meas, b1 = measured()
    N = "noise_0.05"
    four = [(N, m) for m in L.METHODS]
    designs = [
        design_cost("1 minimal: H1 only, noise, lambda 1, n=1500", 1500, [(N, "M2A@0.5"), (N, "B3A@0.5")], meas, b1,
                    "primary only; H2/H3 not estimable; power: power_final.csv / power_results.csv"),
        design_cost("2: H1->H2->H3, noise, lambda 1, n=3000", 3000, four, meas, b1,
                    "power: power_final.csv (no power claims in this cost table; review 3)"),
        design_cost("2' recommended: design 2 at n=4000", 4000, four, meas, b1,
                    "power: power_final.csv"),
        design_cost("2+P2: design 2 plus B3A@0.5 at lambda 0.5 (validation-selected comparator)", 3000,
                    four + [(N, "B3A@0.5", 0.5)], meas, b1, "adds the review-1 deployment comparison"),
        design_cost("3 higher-confidence: n=4000, noise confirmatory + clean and blur_2 secondary", 4000,
                    four + [(c, m) for c in ["clean", "blur_2"] for m in L.METHODS], meas, b1,
                    "secondary conditions Holm within, outside the confirmatory sequence"),
        design_cost("3b add-on: design 2 with detector seeds 1 and 2 (existing checkpoints, no retraining)", 3000,
                    four, meas, b1, "generalisation over detector training seed; separate estimand", detector_seeds=3),
        design_cost("ref: interim size n=2200 (design 2 methods)", 2200, four, meas, b1, "reference size only (earlier analytic approximation; superseded)"),
        design_cost("ref: existing test_heldout (109 mirror scenes, held-out palettes)", 105, four, meas, b1,
                    "different population (unseen palettes); used for E1 detector evaluation"),
        design_cost("ref: double sampler seeds (K=32) at design-2 n", 3000, four + four, meas, b1,
                    "cost of 32 trajectories per scene (assumes cost linear in trajectories)"),
    ]
    pd.DataFrame(designs).to_csv(P3 / "compute_budget.csv", index=False)
    summary = meas.groupby(["condition", "method"]).agg(s_mirror_min=("s_mirror", "min"), s_mirror_median=("s_mirror", "median"),
                                                         s_mirror_max=("s_mirror", "max"), s_free_median=("s_free", "median")).reset_index()
    (P3 / "compute_inputs.json").write_text(json.dumps({
        "machine": "Apple M5 Pro, 18 cores, 24 GB (sysctl); held-out runs used 4 processes, 2026-12-11 22:53 to 2026-12-12 02:07",
        "observed_heldout_total_process_hours": 12.87, "observed_heldout_wall_hours_4proc": 3.23,
        "B1_s_per_scene": b1, "mirror_rate": MIRROR_RATE, "eligible_rate": ELIGIBLE_RATE,
        "per_scene_seconds_by_condition_method": summary.to_dict(orient="records"),
        "bytes_per_scene_per_run_median": float(meas.bytes_per_scene.median()), "assumptions": {k: str(v) for k, v in ASSUME.items()},
        "caveat": "noise_0.05 runs (first 90 min of the batch) were ~1.5-2x slower than clean/blur; whether this is the "
                  "condition or machine state at the time is not identifiable from the logs, so min-max ranges are used."},
        indent=1))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(pd.DataFrame(designs).round(2).to_string())


if __name__ == "__main__":
    main()

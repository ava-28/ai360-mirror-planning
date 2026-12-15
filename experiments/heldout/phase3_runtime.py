# Phase 3: local runtime estimates for the confirmatory experiment from the MEASURED benchmark
# (outputs/phase3_benchmark/*.json, produced by experiments/confirm/benchmark.py on previously evaluated scenes).
#   python -m experiments.heldout.phase3_runtime
# -> results/heldout/phase3_power_design/{benchmark_results.csv, runtime_estimates.csv, benchmark_meta.json}
import json
import math
from pathlib import Path

import pandas as pd

B = Path("outputs/phase3_benchmark")
P3 = Path("results/heldout/phase3_power_design")
MIRROR_RATE, ELIGIBLE_RATE = 494 / 1000, 283 / 294      # observed in the test split / held-out mirror scenes
GENERATED = 10000                                        # protocol: seed range 40000-49999 generated in full
FREE = 200
SAFETY = 1.15                                            # allowance for laptop variability (not measured)


def main():
    plan = json.loads((B / "planning.json").read_text())
    rows = plan["rows"] + json.loads((B / "planning_repeat.json").read_text())["rows"] \
        + json.loads((B / "planning_pilot.json").read_text())["rows"]
    bench = pd.DataFrame(rows)
    base = bench[(bench.tag == "w4_s96")].iloc[0]
    bench["speedup_vs_4"] = bench.scenes_per_min / base.scenes_per_min
    bench["efficiency_per_worker_vs_4"] = bench.speedup_vs_4 * 4 / bench.workers
    bench["rss_per_worker_mib"] = bench.peak_rss_workers_mib / bench.workers
    bench.to_csv(P3 / "benchmark_results.csv", index=False)
    render = json.loads((B / "render.json").read_text())
    det = pd.DataFrame(json.loads((B / "detector.json").read_text()))
    det_s = float(det[det.torch_threads == 6].seconds_per_image.iloc[0])
    out = []
    configs = {"conservative": 4, "balanced": 8, "maximum practical": 12}
    for n in [3000, 4000]:
        n_list = n + FREE
        need_gen = math.ceil(n / (MIRROR_RATE * ELIGIBLE_RATE))
        for label, W in configs.items():
            r = bench[bench.tag == f"w{W}_s96"].iloc[0]
            for p2 in [False, True]:
                factor = 1.25 if p2 else 1.0            # one extra guided method (B3A at lambda 0.5) ~ +1/4
                gen_min = GENERATED * render["seconds_per_scene_mean"] / 60
                det_min = n_list * det_s / 60
                plan_min = n / r.scenes_per_min * factor + FREE * 0.5 / 60 / W
                analysis_min = 10.0
                total = gen_min + det_min + plan_min + analysis_min
                out.append({"eligible_n": n, "config": label, "workers": W, "with_P2": p2,
                            "seeds_needed_expected": need_gen, "generation_min": gen_min, "detector_min": det_min,
                            "planning_min": plan_min, "analysis_and_audit_min": analysis_min,
                            "total_h": total / 60, "total_h_with_15pct_allowance": total * SAFETY / 60,
                            "planning_cpu_h": n * r.cpu_s_per_scene * factor / 3600,
                            "peak_planning_memory_gib": r.peak_rss_workers_mib / 1024,
                            "detector_peak_memory_gib": 3.2,
                            "disk_gb": (GENERATED * 70e3 + n_list * 131e3 * 2 + n_list * r.bytes_per_scene * factor) / 1e9})
    pd.DataFrame(out).to_csv(P3 / "runtime_estimates.csv", index=False)
    meta = {"system": plan["system"], "render": render, "detector": det.to_dict("records"),
            "threads": json.loads((B / "threads.json").read_text()),
            "assumptions": {"mirror_rate": MIRROR_RATE, "eligible_rate": ELIGIBLE_RATE, "generated_seeds": GENERATED,
                            "P2_factor": 1.25, "free_scene_s_per_scene": 0.5, "analysis_min": 10, "allowance": SAFETY}}
    (P3 / "benchmark_meta.json").write_text(json.dumps(meta, indent=1))
    print(pd.DataFrame(out)[~pd.DataFrame(out).with_P2].round(2).to_string())


if __name__ == "__main__":
    main()

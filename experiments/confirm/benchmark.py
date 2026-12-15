# Phase 3 compute benchmark on PREVIOUSLY EVALUATED scenes only (frozen held-out test scenes). No new environment,
# no confirmatory scene. Raw outputs go to outputs/phase3_benchmark/ (outside results/); the summary goes to
# results/heldout/phase3_power_design/{benchmark_results.csv, benchmark_meta.json}.
#   python -m experiments.confirm.benchmark threads            # thread / determinism checks (one scene)
#   python -m experiments.confirm.benchmark planning --n-scenes 96 --workers 4 6 8 9 10 12
#   python -m experiments.confirm.benchmark render             # in-memory re-render of existing test seeds
#   python -m experiments.confirm.benchmark detector           # CPU inference on existing test images
# Worker configurations run one after another, never simultaneously. A configuration is skipped and the series is
# stopped if free memory falls below 15% or swap grows by more than 2 GiB.
import argparse
import importlib.util
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/phase3_benchmark"
P3 = ROOT / "results/heldout/phase3_power_design"
PY = sys.executable


def sysinfo():
    q = lambda *a: subprocess.run(a, capture_output=True, text=True).stdout.strip()
    return {"cpu": q("sysctl", "-n", "machdep.cpu.brand_string"), "physical_cores": int(q("sysctl", "-n", "hw.physicalcpu")),
            "perf_level0_cores": int(q("sysctl", "-n", "hw.perflevel0.physicalcpu") or 0),
            "perf_level1_cores": int(q("sysctl", "-n", "hw.perflevel1.physicalcpu") or 0),
            "memory_gib": int(q("sysctl", "-n", "hw.memsize")) / 2 ** 30, "os": q("sw_vers", "-productVersion"),
            "swap": q("sysctl", "-n", "vm.swapusage"), "memory_pressure": q("memory_pressure", "-Q").splitlines()[-1],
            "load": q("sysctl", "-n", "vm.loadavg"), "python": sys.version.split()[0], "numpy": np.__version__,
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}


def swap_used():
    s = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(s.split("used = ")[1].split("M")[0])


def mem_free():
    s = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout
    return float(s.strip().split(":")[-1].strip().rstrip("%"))


THREAD_PROBE = r'''
import json, os, subprocess, sys, time, numpy as np
from experiments.confirm import core
from experiments.confirm.test_core import SCENES, FROZEN, METHODS
meta = {}
for line in open("data/metadata/test.jsonl"):
    r = json.loads(line); meta[r["scene_id"]] = r
ids = open("outputs/heldout_seed0/noise_0.05/test_ids.txt").read().split()
lg = np.load("outputs/heldout_seed0/noise_0.05/test_logits.npy", mmap_mode="r")
k = 57; sid = SCENES[k]
t0 = time.time()
res, _ = core.plan_scene(meta[sid], np.asarray(lg[ids.index(sid)], np.float32), k, METHODS, 1.0,
                         FROZEN["detector"]["temperature"], FROZEN["decoupled_fallback_shift"]["noise_0.05"])
dt = time.time() - t0
nthreads = len(subprocess.run(["ps", "-M", "-p", str(os.getpid())], capture_output=True, text=True).stdout.splitlines()) - 1
ref = {m: np.load(f"results/heldout/runs/{'none/B1/lam0_steps500' if m == 'B1' else 'noise_0.05/' + m.replace('@', '_pi') + '/lam1_steps500'}/trajectories.npz")[f"{sid}/{m}"] for m in METHODS}
diff = max(float(np.abs(ref[m] - res[m]["tau"]).max()) for m in METHODS)
print(json.dumps({"seconds": dt, "threads_after": nthreads, "max_abs_diff_vs_stored": diff,
                  "torch_imported": "torch" in sys.modules}))
'''


def cmd_threads(args):
    rows = []
    limited = {v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                "NUMEXPR_NUM_THREADS")}
    base = {k: v for k, v in os.environ.items() if k not in limited}
    for label, env in [("numerical threads limited to 1", dict(base, **limited)), ("library defaults", base)]:
        r = json.loads(subprocess.run([PY, "-c", THREAD_PROBE], env=env, cwd=ROOT, capture_output=True,
                                      text=True, check=True).stdout.strip().splitlines()[-1])
        rows.append({"setting": label, **r})
        print(label, r, flush=True)
    (OUT / "threads.json").write_text(json.dumps(rows, indent=1))


def summarize(tag, wall, cpu, mon_path, prog_path, S, W, ok_diff):
    mon = json.loads(Path(mon_path).read_text())
    smp = [s for s in mon["samples"] if "error" not in s]
    prog = [json.loads(l) for l in open(prog_path)]
    t = np.sort([p["t_rel"] for p in prog])
    q1, q3 = t[len(t) // 4], t[(3 * len(t)) // 4]
    steady = (len(t) // 2) / (q3 - q1) * 60 if q3 > q1 else np.nan
    secs = np.array([p["seconds"] for p in prog])
    half = len(prog) // 2
    order = np.argsort([p["finished"] for p in prog])
    early, late = secs[order[:half]].mean(), secs[order[half:]].mean()
    return {"tag": tag, "workers": W, "scenes": S, "wall_s": wall, "pool_start_s": mon["pool_start_seconds"],
            "cpu_s": cpu, "scenes_per_min": S / wall * 60, "steady_scenes_per_min": steady,
            "cpu_s_per_scene": cpu / S, "mean_scene_s_in_worker": float(secs.mean()),
            "scene_s_first_half": float(early), "scene_s_second_half": float(late),
            "peak_rss_workers_mib": max(s["rss_mib"] for s in smp), "mean_cpu_pct": float(np.mean([s["cpu_pct"] for s in smp])),
            "peak_threads_workers": max(s["threads"] for s in smp),
            "threads_per_worker": max(s["threads"] for s in smp) / W,
            "min_mem_free_pct": min(s["mem_free_pct"] for s in smp),
            "swap_start_mib": smp[0]["swap_used_mib"], "swap_max_mib": max(s["swap_used_mib"] for s in smp),
            "bytes_per_scene": float(np.mean([p["bytes"] for p in prog if p["ok"]])),
            "failures": sum(not p["ok"] for p in prog), "identical_to_stored_heldout": ok_diff}


def compare_with_stored(scene_dir):
    """All benchmark scenes must be identical to the stored held-out trajectories (same seed = same position)."""
    from experiments.confirm.test_core import METHODS, run_dir
    stored = {m: np.load(ROOT / run_dir(m) / "trajectories.npz") for m in METHODS}
    worst = 0.0
    for f in sorted(Path(scene_dir).glob("*.npz")):
        with np.load(f) as z:
            sid = str(z["scene"])
            for m in METHODS:
                worst = max(worst, float(np.abs(stored[m][f"{sid}/{m}"] - z[f"{m}/tau"]).max()))
    return worst


def cmd_planning(args):
    rows = []
    swap0 = swap_used()
    for W in args.workers:
        free, sw = mem_free(), swap_used()
        if free < 15 or sw - swap0 > 2048:
            print(f"stopping before W={W}: free memory {free}%, swap growth {sw - swap0:.0f} MiB", flush=True)
            break
        tag = f"w{W}_s{args.n_scenes}{args.suffix}"
        if (OUT / tag).exists():
            raise SystemExit(f"{OUT / tag} exists; benchmark outputs are not overwritten")
        r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        t0 = time.time()
        subprocess.run([PY, "-m", "experiments.confirm.launcher", "--mode", "benchmark", "--workers", str(W),
                        "--n-scenes", str(args.n_scenes), "--tag", tag], cwd=ROOT, check=True)
        wall = time.time() - t0
        r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
        diff = compare_with_stored(OUT / tag / "scenes")
        du = sum(f.stat().st_size for f in (OUT / tag).rglob("*") if f.is_file())
        row = summarize(tag, wall, cpu, OUT / tag / "monitor.json", OUT / tag / "progress.jsonl", args.n_scenes, W,
                        diff == 0.0)
        row.update({"output_bytes_total": du, "max_abs_diff_vs_stored": diff})
        rows.append(row)
        print(json.dumps(row), flush=True)
        (OUT / f"planning{args.suffix}.json").write_text(json.dumps({"system": sysinfo(), "rows": rows}, indent=1))
        time.sleep(args.pause)


def regeneration_check(gen, cfg, split, n, stored_lines, stored_rgb):
    """Protocol section 6: regenerate the first n seeds of an existing split in memory and compare (i) the RGB array
    and (ii) the metadata line, rebuilt exactly as generate_dataset.generate writes it, byte for byte with the stored
    line. stored_lines: raw JSONL lines of the split; stored_rgb(i): stored RGB array of the i-th scene."""
    spec = cfg["splits"][split]
    same_rgb = same_meta = 0
    times, mismatches = [], []
    for i in range(n):
        seed = spec["first_seed"] + i
        t0 = time.time()
        xml, meta = gen.sample_scene(seed, spec["palettes"], cfg)
        rgb, mask = gen.render_scene(xml, cfg["image_size"])
        times.append(time.time() - t0)
        meta.update({"scene_id": f"{split}_{seed:06d}", "split": split, "mirror_pixels": int(mask.sum()),
                     "mirror_visible": bool(mask.any())})
        line = json.dumps(gen.round_floats(meta))
        ok_rgb = bool(np.array_equal(stored_rgb(i), rgb))
        ok_meta = line.encode() == stored_lines[i].rstrip("\n").encode()
        same_rgb += ok_rgb
        same_meta += ok_meta
        if not (ok_rgb and ok_meta):
            mismatches.append({"seed": seed, "rgb": ok_rgb, "metadata": ok_meta})
    return {"scenes": n, "identical_rgb": same_rgb, "identical_metadata_bytes": same_meta,
            "passed": same_rgb == n and same_meta == n, "mismatches": mismatches,
            "seconds_per_scene_mean": float(np.mean(times)), "seconds_per_scene_max": float(np.max(times))}


def cmd_render(args):
    spec = importlib.util.spec_from_file_location("gen", ROOT / "environment/scenes/generate_dataset.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    from PIL import Image
    cfg = json.loads((ROOT / "configs/dataset_v1.json").read_text())
    ids = (ROOT / "data/splits/test.txt").read_text().split()
    lines = open(ROOT / "data/metadata/test.jsonl").read().splitlines(keepends=True)
    r = regeneration_check(gen, cfg, "test", args.n, lines,
                           lambda i: np.asarray(Image.open(ROOT / f"data/rgb/test/{ids[i]}.png")))
    r["note"] = "in memory; nothing written to data/"
    print(r)
    (OUT / "render.json").write_text(json.dumps(r, indent=1))
    if not r["passed"]:
        raise SystemExit("regeneration is not identical (images and metadata): do not generate the confirmatory split")


def cmd_detector(args):
    import torch
    from PIL import Image
    from transformers import SegformerForSemanticSegmentation
    from perception.corruptions import corrupt
    from perception.dataset import MEAN, STD
    from perception.models.segformer import mirror_logit
    frozen = json.loads((ROOT / "results/heldout_freeze/frozen.json").read_text())
    scenes = (ROOT / "results/heldout_freeze/scenes.txt").read_text().split()[:args.n]
    split = (ROOT / "data/splits/test.txt").read_text().split()
    pos = {s: k for k, s in enumerate(split)}
    stored = np.load(ROOT / "outputs/heldout_seed0/noise_0.05/test_logits.npy", mmap_mode="r")
    model = SegformerForSemanticSegmentation.from_pretrained(str(ROOT / frozen["detector"]["checkpoint"])).eval()
    rows = []
    for nt in args.threads:
        torch.set_num_threads(nt)
        t0 = time.time()
        out = []
        for start in range(0, len(scenes), 32):
            batch = []
            for s in scenes[start:start + 32]:
                img = np.asarray(Image.open(ROOT / f"data/rgb/test/{s}.png"), dtype=np.float32) / 255
                img = corrupt(img, "noise_0.05", seed=pos[s])
                batch.append(((img - MEAN) / STD).transpose(2, 0, 1))
            with torch.no_grad():
                out.append(mirror_logit(model, torch.from_numpy(np.stack(batch).astype(np.float32))).numpy())
        dt = time.time() - t0
        lg = np.concatenate(out).astype(np.float16).astype(np.float32)
        diff = float(np.abs(lg - np.asarray(stored[:len(scenes)], np.float32)).max())
        rows.append({"torch_threads": nt, "images": len(scenes), "seconds_per_image": dt / len(scenes),
                     "max_abs_logit_diff_vs_stored_float16": diff})
        print(rows[-1], flush=True)
    (OUT / "detector.json").write_text(json.dumps(rows, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("threads")
    p = sub.add_parser("planning")
    p.add_argument("--n-scenes", type=int, default=96)
    p.add_argument("--workers", type=int, nargs="+", default=[4, 6, 8, 9, 10, 12])
    p.add_argument("--pause", type=float, default=30.0)
    p.add_argument("--suffix", default="")
    r = sub.add_parser("render")
    r.add_argument("--n", type=int, default=24)
    d = sub.add_parser("detector")
    d.add_argument("--n", type=int, default=64)
    d.add_argument("--threads", type=int, nargs="+", default=[6, 4, 1])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"system_{args.cmd}.json").write_text(json.dumps(sysinfo(), indent=1))
    {"threads": cmd_threads, "planning": cmd_planning, "render": cmd_render, "detector": cmd_detector}[args.cmd](args)


if __name__ == "__main__":
    main()

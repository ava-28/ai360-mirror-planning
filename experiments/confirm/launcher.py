# Planning launcher for the (future) confirmatory experiment, and the Phase 3 compute benchmark.
#
# PREPARED, NOT EXECUTED for the confirmatory experiment: `--mode confirm` refuses to start unless the freeze chain
# exists and verifies: results/confirm_freeze/design.json (pre-generation design freeze recording the user's
# approval) -> inputs.json (scene list, metadata, split file, selection record) -> logits.json (logits and their id
# mapping). None of these files exists in Phase 3.
#
#   benchmark (previously evaluated frozen held-out scenes only, outputs outside results/):
#     python -m experiments.confirm.launcher --mode benchmark --workers 8 --n-scenes 36 --tag w8
#   confirmatory (only after the freezes; see EXECUTION_PLAN.md):
#     caffeinate -i -s python -m experiments.confirm.launcher --mode confirm --workers 8
#
# Design (revised after independent review 4):
#   * unit of work = one scene, all methods; sampler seed = global position of the scene in the frozen scene list
#     (each method is sampled independently with that seed, so planning methods one at a time gives the same numbers);
#   * every scene ends in exactly one TERMINAL record, written to a private temporary file and published with a hard
#     link, which never replaces an existing file. Each method in the record has status "ok" or "failed" (failed =
#     still raising after one deterministic retry of that method), with the attempt count and the error. A failed
#     method does not discard the other methods of the scene;
#   * restart = plan only the scenes without a terminal record. Terminal records, including failures, are never
#     replanned (failures are imputed by the pre-registered rule). The scene set, seeds and methods are fixed by the
#     freeze; nothing depends on any outcome; the audit and the analysis need one terminal record per frozen scene;
#   * an exclusive kernel lock (fcntl.flock) is held for the whole run and released by the OS if the process dies;
#     the manifest is checked after the lock is taken; a folder holding another configuration is never touched.
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one numerical thread per worker (results verified identical, BENCHMARK.md)

import argparse
import fcntl
import hashlib
import json
import multiprocessing as mp
import platform
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FREEZE_DIR = "results/confirm_freeze"
# every file that can change the planned numbers; each must also be in the design freeze
CODE = ["experiments/confirm/core.py", "experiments/confirm/launcher.py", "planning/integration/guided_planner.py",
        "geometry/projection/floor_projection.py", "geometry/projection/camera.py",
        "guidance/method_2_pixel_uncertainty/log_survival.py", "trajectory_planner/trajectory.py",
        "trajectory_planner/prior.py", "trajectory_planner/score.py", "trajectory_planner/diffusion.py",
        "trajectory_planner/guidance.py"]
ARRAYS = ("tau", "collided", "clearance", "path_length", "mode", "wide")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_meta(path, keep=None):
    meta = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if keep is None or r["scene_id"] in keep:
                meta[r["scene_id"]] = r
    return meta


def verify_freeze_chain(root):
    """Loads and verifies design.json -> inputs.json -> logits.json. Returns (design, inputs, logits_record).
    Shared by the launcher, the audit and the analysis."""
    fz = Path(root) / FREEZE_DIR
    for name in ("design.json", "inputs.json", "logits.json"):
        if not (fz / name).exists():
            raise SystemExit(f"{FREEZE_DIR}/{name} missing: the protocol is not frozen or not approved, or the "
                             "inputs are not final; refusing to start")
    design = json.loads((fz / "design.json").read_text())
    if design.get("approved_by_user") is not True:
        raise SystemExit("design freeze does not record the user's approval; refusing to start")
    inputs = json.loads((fz / "inputs.json").read_text())
    lg = json.loads((fz / "logits.json").read_text())
    if inputs.get("design_sha256") != sha(fz / "design.json") or lg.get("inputs_sha256") != sha(fz / "inputs.json"):
        raise SystemExit("freeze chain broken (design -> inputs -> logits); refusing to start")
    bad = [p for p, s in design["code_sha256"].items() if not (Path(root) / p).exists() or sha(Path(root) / p) != s]
    bad += [f"{p} (not in design freeze)" for p in CODE if p not in design["code_sha256"]]
    for key, path in inputs["files"].items():
        if not (Path(root) / path).exists() or sha(Path(root) / path) != inputs["sha256"][key]:
            bad.append(path)
    ldir = Path(root) / lg["dir"]
    for f in ("confirm_logits.npy", "confirm_ids.txt"):
        if not (ldir / f).exists() or sha(ldir / f) != lg["sha256"][f]:
            bad.append(f)
    if bad:
        raise SystemExit(f"frozen files changed or missing from the freeze, refusing to start: {bad}")
    scenes = (Path(root) / inputs["files"]["scenes"]).read_text().split()
    if (ldir / "confirm_ids.txt").read_text().split() != scenes:
        raise SystemExit("logit id mapping does not equal the frozen scene list; refusing to start")
    return design, inputs, lg


def load_config(args):
    """Planning configuration (everything that determines the numbers), scene list, positions, metadata, logits."""
    if args.mode == "benchmark":
        frozen = json.loads((ROOT / "results/heldout_freeze/frozen.json").read_text())
        scenes_all = (ROOT / "results/heldout_freeze/scenes.txt").read_text().split()
        meta = read_meta(ROOT / "data/metadata/test.jsonl", set(scenes_all))
        logits_dir = ROOT / "outputs/heldout_seed0/noise_0.05"
        cfg = {"mode": "benchmark", "methods": ["B1", "M2A@0.5", "B3A@0.5", "M2D@0.05", "B3D@0.05"], "lam": 1.0,
               "temperature": frozen["detector"]["temperature"],
               "decoupled_shift": frozen["decoupled_fallback_shift"]["noise_0.05"], "steps": 500, "samples": 16,
               "scenes_sha256": frozen["scenes_sha256"],
               "logits_sha256": sha(logits_dir / "test_logits.npy"), "ids_sha256": sha(logits_dir / "test_ids.txt"),
               "logits_file": "test_logits.npy", "ids_file": "test_ids.txt"}
        from experiments.confirm.core import goal_blocked
        eligible = [k for k, s in enumerate(scenes_all)
                    if meta[s]["mirror"] is not None and not goal_blocked(meta[s])]
        pick = np.linspace(0, len(eligible) - 1, args.n_scenes).round().astype(int)
        return cfg, scenes_all, [eligible[i] for i in pick], meta, logits_dir
    design, inputs, lg = verify_freeze_chain(ROOT)
    scenes_all = (ROOT / inputs["files"]["scenes"]).read_text().split()
    meta = read_meta(ROOT / inputs["files"]["metadata"], set(scenes_all))
    cfg = {k: design[k] for k in ("methods", "lam", "temperature", "decoupled_shift", "steps", "samples")}
    cfg.update({"mode": "confirm", "design_sha256": inputs["design_sha256"], "inputs_sha256": lg["inputs_sha256"],
                "scenes_sha256": inputs["sha256"]["scenes"], "metadata_sha256": inputs["sha256"]["metadata"],
                "logits_sha256": lg["sha256"]["confirm_logits.npy"], "ids_sha256": lg["sha256"]["confirm_ids.txt"],
                "logits_file": "confirm_logits.npy", "ids_file": "confirm_ids.txt"})
    return cfg, scenes_all, list(range(len(scenes_all))), meta, ROOT / lg["dir"]


def config_hash(cfg, positions):
    code_hash = {p: sha(ROOT / p) for p in CODE}
    return hashlib.sha256(json.dumps({"cfg": cfg, "code": code_hash, "positions": positions},
                                     sort_keys=True).encode()).hexdigest(), code_hash


def record_path(scene_dir, pos, sid):
    return Path(scene_dir) / f"{pos:05d}_{sid}.npz"


# ---------------------------------------------------------------- one scene -> one terminal record
def plan_record(pos, sid, cfg_hash, meta, get_logits, cfg, planner=None):
    """Arrays of the terminal record of one scene. Each method is attempted at most twice (same seed)."""
    from experiments.confirm import core
    planner = planner or core.plan_scene
    arrays = {"config_hash": np.array(cfg_hash), "scene": np.array(sid), "position": np.array(pos),
              "seed": np.array(pos), "goal_blocked": np.array(core.goal_blocked(meta)),
              "has_mirror": np.array(meta["mirror"] is not None), "methods": np.array(json.dumps(cfg["methods"]))}
    for m in cfg["methods"]:
        err, attempts = "", 0
        for attempts in (1, 2):
            try:
                raw = np.asarray(get_logits(), dtype=np.float32)
                res, _ = planner(meta, raw, pos, [m], cfg["lam"], cfg["temperature"], cfg["decoupled_shift"],
                                 cfg["steps"], cfg["samples"])
                r = res[m]
                for k in ARRAYS:
                    arrays[f"{m}/{k}"] = r[k]
                arrays[f"{m}/lam_used"] = np.array(r["lam_used"])
                arrays[f"{m}/info"] = np.array(json.dumps(r["info"]))
                err = ""
                break
            except Exception:
                err = traceback.format_exc()
                for k in ARRAYS + ("lam_used", "info"):
                    arrays.pop(f"{m}/{k}", None)
        arrays[f"{m}/status"] = np.array("failed" if err else "ok")
        arrays[f"{m}/attempts"] = np.array(attempts)
        arrays[f"{m}/error"] = np.array(err)
    return arrays


def publish(final, arrays):
    """Atomic, no-overwrite publication. Returns True if this call created the record, False if one existed
    (the existing record is kept untouched)."""
    final = Path(final)
    tmp = final.with_name(final.name + f".tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    try:
        os.link(tmp, final)                 # fails with FileExistsError instead of replacing
        return True
    except FileExistsError:
        return False
    finally:
        tmp.unlink()


_W = {}


def _init(meta, logits_path, ids_path, cfg):
    _W["meta"], _W["cfg"] = meta, cfg
    _W["logits"] = np.load(logits_path, mmap_mode="r")
    _W["index"] = {s: i for i, s in enumerate(Path(ids_path).read_text().split())}


def _plan(task):
    pos, sid, scene_dir, cfg_hash = task
    t0 = time.time()
    arrays = plan_record(pos, sid, cfg_hash, _W["meta"][sid], lambda: _W["logits"][_W["index"][sid]], _W["cfg"])
    final = record_path(scene_dir, pos, sid)
    created = publish(final, arrays)
    failed = [m for m in _W["cfg"]["methods"] if str(arrays[f"{m}/status"]) == "failed"]
    return {"pos": pos, "scene": sid, "ok": not failed, "failed_methods": failed, "created": created,
            "attempts": {m: int(arrays[f"{m}/attempts"]) for m in _W["cfg"]["methods"]},
            "errors": {m: str(arrays[f"{m}/error"]) for m in failed},
            "seconds": time.time() - t0, "pid": os.getpid(), "bytes": final.stat().st_size, "finished": time.time()}


def has_terminal_record(path, cfg_hash):
    """True if a readable terminal record of this configuration exists. A record of another configuration or an
    unreadable file in the folder stops the run (it is never replaced)."""
    if not Path(path).exists():
        return False
    try:
        with np.load(path) as z:
            h = str(z["config_hash"])
    except Exception:
        raise SystemExit(f"unreadable record {path}: inspect it; records are never replaced automatically")
    if h != cfg_hash:
        raise SystemExit(f"record {path} belongs to another configuration; refusing to continue")
    return True


def acquire_lock(out):
    """Exclusive kernel lock on out/LOCK, held until the returned file is closed or the process ends."""
    f = open(Path(out) / "LOCK", "a+")
    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        raise SystemExit(f"another launcher holds the lock on {out}")
    f.seek(0)
    f.truncate()
    f.write(str(os.getpid()))
    f.flush()
    return f


# ---------------------------------------------------------------- resource monitor (benchmark)
class Monitor(threading.Thread):
    def __init__(self, interval=2.0):
        super().__init__(daemon=True)
        self.interval, self.samples, self.stop = interval, [], threading.Event()

    def run(self):
        me = os.getpid()
        while not self.stop.is_set():
            try:
                ps = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,rss=,%cpu="], capture_output=True, text=True).stdout
                kids = [l.split() for l in ps.splitlines() if l.split()[1] == str(me)]
                rss = sum(int(k[2]) for k in kids) / 1024
                cpu = sum(float(k[3]) for k in kids)
                threads = 0
                for k in kids:
                    t = subprocess.run(["ps", "-M", "-p", k[0]], capture_output=True, text=True).stdout
                    threads += max(0, len(t.splitlines()) - 1)
                swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
                used = float(swap.split("used = ")[1].split("M")[0])
                mp_ = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout
                free = float(mp_.strip().split(":")[-1].strip().rstrip("%")) if "percentage" in mp_ else float("nan")
                self.samples.append({"t": time.time(), "workers": len(kids), "rss_mib": rss, "cpu_pct": cpu,
                                     "threads": threads, "swap_used_mib": used, "mem_free_pct": free})
            except Exception as e:                   # monitoring must never break the run
                self.samples.append({"t": time.time(), "error": repr(e)})
            self.stop.wait(self.interval)


def run(cfg, scenes_all, positions, meta, logits_dir, out, workers, monitor=False):
    meta = {scenes_all[p]: meta[scenes_all[p]] for p in positions}     # workers get only the scenes they plan
    cfg_hash, code_hash = config_hash(cfg, positions)
    out = Path(out)
    scene_dir = out / "scenes"
    scene_dir.mkdir(parents=True, exist_ok=True)
    lock = acquire_lock(out)
    try:
        manifest = out / "manifest.json"                # checked only while holding the lock
        if manifest.exists():
            if json.loads(manifest.read_text())["config_hash"] != cfg_hash:
                raise SystemExit(f"{out} holds results of another configuration; refusing to touch it")
        else:
            manifest.write_text(json.dumps({"config_hash": cfg_hash, "config": cfg, "code_sha256": code_hash,
                                            "positions": positions, "scenes": [scenes_all[p] for p in positions],
                                            "n_scenes": len(positions), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                                            "python": sys.version, "numpy": np.__version__,
                                            "platform": platform.platform()}, indent=1))
        for tmp in scene_dir.glob("*.tmp*.npz"):         # private temporaries of a dead run (we hold the lock)
            tmp.unlink()
        todo = [(p, scenes_all[p], str(scene_dir), cfg_hash) for p in positions
                if not has_terminal_record(record_path(scene_dir, p, scenes_all[p]), cfg_hash)]
        print(f"{len(positions)} scenes, {len(positions) - len(todo)} with a terminal record, {len(todo)} to plan, "
              f"{workers} workers -> {out}", flush=True)
        if not todo:
            print("nothing to do", flush=True)
            return
        mon = Monitor() if monitor else None
        if mon:
            mon.start()
        log = open(out / "progress.jsonl", "a")
        fails = open(out / "failures.jsonl", "a")
        t_start = time.time()
        n_done = n_fail = 0
        with mp.get_context("spawn").Pool(workers, initializer=_init,
                                          initargs=(meta, str(logits_dir / cfg["logits_file"]),
                                                    str(logits_dir / cfg["ids_file"]), cfg)) as pool:
            t_ready = time.time()
            for r in pool.imap_unordered(_plan, todo, chunksize=1):
                r["t_rel"] = r["finished"] - t_start
                log.write(json.dumps(r) + "\n")
                log.flush()
                n_done += 1
                if not r["ok"]:
                    n_fail += 1
                    fails.write(json.dumps(r) + "\n")
                    fails.flush()
                rate = n_done / (time.time() - t_start)
                if n_done % max(1, len(todo) // 20) == 0 or n_done == len(todo):
                    print(f"{time.strftime('%H:%M:%S')} {n_done}/{len(todo)} ({n_fail} with a failed method)  "
                          f"{60 * rate:.1f} scenes/min  ETA {(len(todo) - n_done) / rate / 60:.1f} min", flush=True)
        wall = time.time() - t_start
        if mon:
            mon.stop.set()
            mon.join()
            (out / "monitor.json").write_text(json.dumps({"samples": mon.samples, "wall": wall,
                                                          "pool_start_seconds": t_ready - t_start}, indent=0))
        print(f"done: {n_done} terminal records ({n_fail} with a failed method), {wall / 60:.2f} min", flush=True)
    finally:
        lock.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["benchmark", "confirm"], required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-scenes", type=int, default=36, help="benchmark only: number of eligible mirror scenes")
    ap.add_argument("--tag", default=None, help="benchmark only: output subfolder")
    args = ap.parse_args()
    cfg, scenes_all, positions, meta, logits_dir = load_config(args)
    out = (ROOT / "outputs/phase3_benchmark" / (args.tag or f"w{args.workers}") if args.mode == "benchmark"
           else ROOT / "results/confirm/planning")
    run(cfg, scenes_all, positions, meta, logits_dir, out, args.workers, monitor=args.mode == "benchmark")


if __name__ == "__main__":
    main()

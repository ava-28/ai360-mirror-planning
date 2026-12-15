# Preparation steps of the (future) confirmatory experiment. PREPARED IN PHASE 3, NOT EXECUTED.
# Order (EXECUTION_PLAN.md; revised after independent reviews 4 and 5):
#   0. prepare config                    writes configs/confirm_v1.json (dataset v1 + split "confirm", seeds 40000-49999)
#   1. prepare freeze-design --n 4000 --free 200 --margin-m M --path-bound-m B --path-rule e
#                            --i-have-written-user-approval "<who, date, message>"
#                                        PRE-GENERATION design freeze: protocol, code, dataset config (fixed seed
#                                        range), checkpoint file manifest, analysis options, user approval
#   2. python environment/scenes/generate_dataset.py --config configs/confirm_v1.json --splits confirm
#   3. prepare scene-list                metadata only; n, m and the seed range come from the design freeze
#   4. prepare freeze-inputs             recomputes the selection and validates it; hashes scene list, selection,
#                                        metadata, split file, every selected image, every checkpoint file
#   5. prepare logits                    detector inference under a lock; batches bound to frozen inputs and to the
#                                        inference environment; atomic no-replace writes; recoverable finalisation
#   6. launcher --mode confirm; 7. audit; 8. analyze
# Candidate population (review 5, finding 7): exactly the seeds of the frozen configuration (40000-49999). There is
# no extension. If it holds fewer than n eligible mirror scenes or m mirror-free scenes, preparation stops and the
# experiment is not run as frozen (a new design freeze, approved by the user, would be needed).
import argparse
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FREEZE = ROOT / "results/confirm_freeze"
LOGITS = ROOT / "outputs/confirm_seed0/noise_0.05"
SPLIT = "confirm"
METHODS = ["B1", "M2A@0.5", "B3A@0.5", "M2D@0.05", "B3D@0.05"]     # + "B3A@0.5" at lambda 0.5 only if P2 is approved
BATCH = 32
DESIGN_CODE = ["experiments/confirm/core.py", "experiments/confirm/launcher.py", "experiments/confirm/prepare.py",
               "experiments/confirm/audit.py", "experiments/confirm/analyze.py", "experiments/heldout/phase3_lib.py",
               "planning/integration/guided_planner.py", "geometry/projection/floor_projection.py",
               "geometry/projection/camera.py", "guidance/method_2_pixel_uncertainty/log_survival.py",
               "trajectory_planner/trajectory.py", "trajectory_planner/prior.py", "trajectory_planner/score.py",
               "trajectory_planner/diffusion.py", "trajectory_planner/guidance.py",
               "environment/scenes/generate_dataset.py", "perception/corruptions.py", "perception/models/segformer.py",
               "perception/dataset.py", "configs/confirm_v1.json",
               "results/heldout/phase3_power_design/PREREGISTRATION_DRAFT.md"]
DETECTOR_CODE = ("perception/corruptions.py", "perception/models/segformer.py", "perception/dataset.py")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def write_new(path, text):
    """Create a text file that must not exist yet (exclusive create)."""
    with open(path, "x") as f:
        f.write(text)


def publish_npy(final, arr):
    """Atomic, no-replace publication of an .npy array: unique temporary file, then hard link (fails if it exists)."""
    final = Path(final)
    tmp = final.with_name(f"{final.name}.tmp{os.getpid()}.npy")
    np.save(tmp, arr)
    try:
        os.link(tmp, final)
        return True
    except FileExistsError:
        return False
    finally:
        tmp.unlink()


def publish_npz(final, **arrays):
    final = Path(final)
    tmp = final.with_name(f"{final.name}.tmp{os.getpid()}.npz")
    np.savez(tmp, **arrays)
    try:
        os.link(tmp, final)
        return True
    except FileExistsError:
        return False
    finally:
        tmp.unlink()


def publish_text(final, text):
    final = Path(final)
    tmp = final.with_name(f"{final.name}.tmp{os.getpid()}")
    tmp.write_text(text)
    try:
        os.link(tmp, final)
        return True
    except FileExistsError:
        return False
    finally:
        tmp.unlink()


class PrepareLock:
    """Exclusive kernel lock for every preparation step (released by the OS if the process dies)."""

    def __enter__(self):
        FREEZE.mkdir(parents=True, exist_ok=True)
        self.f = open(FREEZE / "prepare.LOCK", "a+")
        try:
            fcntl.flock(self.f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.f.close()
            raise SystemExit("another preparation step holds the lock; refusing to run concurrently")
        return self

    def __exit__(self, *exc):
        self.f.close()


def checkpoint_manifest(ckdir):
    """SHA-256 of every file in the checkpoint directory (weights, config.json and anything from_pretrained reads)."""
    ckdir = ROOT / ckdir
    return {p.name: sha(p) for p in sorted(ckdir.iterdir()) if p.is_file()}


def multiplicity_graph(w):
    """Revised design (PI, before review 7): graphical procedure (Bretz et al. 2009) on four hypotheses.
    A = H1 collision superiority (Part A, primary), B = H1 clipped path superiority (Part B), H2 = H2 collision
    superiority, H3 = interaction. Safety chain A -> H2 -> H3 -> B and B -> A; initial weights A: w, B: 1 - w."""
    return {"procedure": "graphical (Bretz, Maurer, Brannath, Posch 2009) on e-value p-values min(1, 1/E)",
            "weights": {"A": w, "B": round(1 - w, 12), "H2": 0.0, "H3": 0.0},
            "transitions": {"A": {"H2": 1.0}, "H2": {"H3": 1.0}, "H3": {"B": 1.0}, "B": {"A": 1.0}},
            "path_NI": "if a margin is set: tested at the level finally available to B (nested in B; no alpha spent)"}


def cmd_config(args):
    out = ROOT / "configs/confirm_v1.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    cfg = json.loads((ROOT / "configs/dataset_v1.json").read_text())
    cfg["name"] = "mirror_dataset_v1_confirm"
    cfg["description"] += " Confirmatory split: same generator parameters as dataset v1, new seed range."
    cfg["splits"] = {SPLIT: {"first_seed": 40000, "count": 10000, "palettes": "seen"}}
    write_new(out, json.dumps(cfg, indent=2) + "\n")
    print("wrote", out)


def cmd_freeze_design(args):
    """Step 1, before any confirmatory scene exists."""
    with PrepareLock():
        out = FREEZE / "design.json"
        if out.exists():
            raise SystemExit(f"{out} exists; a freeze is never overwritten")
        if not args.i_have_written_user_approval:
            raise SystemExit("the user's written approval must be recorded")
        if not 0 < args.safety_weight < 1 or not args.path_bound_m > 0 or (args.margin_m is not None
                                                                          and not args.margin_m > 0):
            raise SystemExit("invalid analysis settings")
        if (ROOT / f"data/metadata/{SPLIT}.jsonl").exists():
            raise SystemExit("confirmatory scenes already exist: the design freeze must precede generation")
        held = json.loads((ROOT / "results/heldout_freeze/frozen.json").read_text())
        spec = json.loads((ROOT / "configs/confirm_v1.json").read_text())["splits"][SPLIT]
        ck = checkpoint_manifest(held["detector"]["checkpoint"])
        if ck.get("model.safetensors") != held["detector"]["sha256"]:
            raise SystemExit("checkpoint weights differ from the held-out freeze")
        design = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "approved_by_user": True,
                  "approval_record": args.i_have_written_user_approval,
                  "methods": METHODS, "lam": 1.0, "temperature": held["detector"]["temperature"],
                  "decoupled_shift": held["decoupled_fallback_shift"]["noise_0.05"], "steps": 500, "samples": 16,
                  "corruption": "noise_0.05", "split": SPLIT, "n_mirror": args.n, "n_free": args.free,
                  "seed_range": [spec["first_seed"], spec["first_seed"] + spec["count"]],
                  "checkpoint_dir": held["detector"]["checkpoint"], "checkpoint_files_sha256": ck,
                  "detector_inference": {"device": "cpu", "torch_threads": args.detector_threads, "batch": BATCH,
                                         "dtype_saved": "float16", "noise_seed": "position in the frozen split file"},
                  "analysis": {"path_rule": "e", "margin_m": args.margin_m,
                               "path_bound_m": args.path_bound_m, "lams": [0.25, 0.5, 0.75], "alpha": 0.025,
                               "multiplicity": multiplicity_graph(args.safety_weight)},
                  "code_sha256": {p: sha(ROOT / p) for p in DESIGN_CODE}}
        write_new(out, json.dumps(design, indent=1))
    print("wrote", out)


def load_design():
    p = FREEZE / "design.json"
    if not p.exists():
        raise SystemExit("no design freeze: run freeze-design (with the user's approval) first")
    design = json.loads(p.read_text())
    if design.get("approved_by_user") is not True:
        raise SystemExit("design freeze does not record the user's approval")
    changed = [f for f, s in design["code_sha256"].items() if sha(ROOT / f) != s]
    if changed:
        raise SystemExit(f"files changed since the design freeze: {changed}")
    return design, sha(p)


# ---------------------------------------------------------------- selection (shared with the audit)
def scene_seed(r):
    return int(r["seed"])


def check_population(rows, split_ids, seed_range):
    """Review 6, blocker 2: the candidate population is the COMPLETE frozen seed range. The split file must list
    every scene of the range exactly once, in seed order (the detector noise seed is the split position), and the
    metadata must hold exactly one row for every one of those scenes and nothing else."""
    lo, hi = seed_range
    expected = [f"{SPLIT}_{s:06d}" for s in range(lo, hi)]
    exp_set = set(expected)
    if split_ids != expected:
        dup = len(split_ids) - len(set(split_ids))
        miss = sorted(exp_set - set(split_ids))
        unexp = sorted(set(split_ids) - exp_set)
        raise SystemExit(f"split file does not list the complete frozen seed range {lo}-{hi - 1} exactly once in seed "
                         f"order: {len(miss)} missing {miss[:5]}, {len(unexp)} unexpected {unexp[:5]}, {dup} "
                         "duplicates" + ("" if miss or unexp or dup else ", order differs"))
    ids = [r.get("scene_id") for r in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate scene ids in the metadata")
    seeds = [scene_seed(r) for r in rows]
    if len(set(seeds)) != len(seeds):
        raise SystemExit("duplicate seeds in the metadata")
    bad = [r["scene_id"] for r in rows if r["scene_id"] != f"{SPLIT}_{scene_seed(r):06d}"]
    if bad:
        raise SystemExit(f"metadata rows whose scene id does not match their seed: {bad[:5]}")
    miss, unexp = sorted(exp_set - set(ids)), sorted(set(ids) - exp_set)
    if unexp:
        raise SystemExit(f"metadata rows outside the frozen seed range: {unexp[:5]}")
    if miss:
        raise SystemExit(f"candidate population incomplete: {len(miss)} seeds of the frozen range {lo}-{hi - 1} have "
                         f"no metadata row {miss[:5]}; selection refuses an incomplete population")


def select_scenes(rows, n, n_free, seed_range, split_ids):
    """The selection rule: first n eligible mirror scenes (mirror present, goal not in the true footprint) and first
    n_free mirror-free scenes, in seed order, among ALL seeds of the frozen range. Metadata only. Refuses an
    incomplete, duplicated or out-of-range candidate population (check_population) and an insufficient one (no
    extension)."""
    from experiments.confirm.core import goal_blocked
    check_population(rows, split_ids, seed_range)
    lo, hi = seed_range
    rows = sorted(rows, key=scene_seed)
    mirror = [r["scene_id"] for r in rows if r["mirror"] is not None and not goal_blocked(r)]
    free = [r["scene_id"] for r in rows if r["mirror"] is None]
    if len(mirror) < n or len(free) < n_free:
        raise SystemExit(f"candidate population insufficient: {len(mirror)} eligible mirror, {len(free)} mirror-free "
                         f"scenes in seeds {lo}-{hi - 1}; the frozen design cannot be run (no extension; a new design "
                         "freeze approved by the user would be required)")
    blocked = sum(1 for r in rows if r["mirror"] is not None and goal_blocked(r)
                  and scene_seed(r) <= int(mirror[n - 1].split("_")[-1]))
    return mirror[:n], free[:n_free], blocked


def validate_selection(rows, scenes, sel, design, split_ids):
    """Recomputes the selection from the frozen metadata and compares it with the frozen list and record."""
    if len(scenes) != len(set(scenes)):
        raise SystemExit("duplicate scenes in the frozen scene list")
    mirror, free, _ = select_scenes(rows, design["n_mirror"], design["n_free"], design["seed_range"], split_ids)
    if scenes != mirror + free:
        raise SystemExit("frozen scene list differs from the selection rule applied to the frozen metadata")
    n, m = design["n_mirror"], design["n_free"]
    if (sel["n_mirror"], sel["n_free"], sel["eligible_positions"], sel["free_positions"]) != (n, m, [0, n], [n, n + m]):
        raise SystemExit("selection record does not match the design freeze")
    return mirror, free


def read_rows(path):
    return [json.loads(l) for l in open(path)]


def cmd_scene_list(args):
    with PrepareLock():
        design, _ = load_design()
        out = FREEZE / "scenes.txt"
        if out.exists():
            raise SystemExit(f"{out} exists")
        rows = read_rows(ROOT / f"data/metadata/{SPLIT}.jsonl")
        split_ids = (ROOT / f"data/splits/{SPLIT}.txt").read_text().split()
        mirror, free, blocked = select_scenes(rows, design["n_mirror"], design["n_free"], design["seed_range"],
                                              split_ids)
        n, m = design["n_mirror"], design["n_free"]
        write_new(out, "\n".join(mirror + free) + "\n")
        write_new(FREEZE / "scene_selection.json", json.dumps({
            "rule": "first n eligible mirror scenes (mirror present, goal not in true footprint) and first m "
                    "mirror-free scenes, in seed order, within the frozen seed range; metadata only",
            "n_mirror": n, "n_free": m, "eligible_positions": [0, n], "free_positions": [n, n + m],
            "last_mirror_scene": mirror[-1], "goal_blocked_skipped": blocked}, indent=1))
    print(f"wrote {out}: {n} mirror + {m} mirror-free scenes")


def cmd_freeze_inputs(args):
    with PrepareLock():
        out = FREEZE / "inputs.json"
        if out.exists():
            raise SystemExit(f"{out} exists; a freeze is never overwritten")
        design, design_sha = load_design()
        rows = read_rows(ROOT / f"data/metadata/{SPLIT}.jsonl")
        scenes = (FREEZE / "scenes.txt").read_text().split()
        sel = json.loads((FREEZE / "scene_selection.json").read_text())
        split_ids = (ROOT / f"data/splits/{SPLIT}.txt").read_text().split()
        validate_selection(rows, scenes, sel, design, split_ids)
        if checkpoint_manifest(design["checkpoint_dir"]) != design["checkpoint_files_sha256"]:
            raise SystemExit("checkpoint directory differs from the design freeze")
        images = {s: sha(ROOT / f"data/rgb/{SPLIT}/{s}.png") for s in scenes}
        write_new(FREEZE / "images.json", json.dumps(images, indent=0))
        files = {"scenes": "results/confirm_freeze/scenes.txt",
                 "selection": "results/confirm_freeze/scene_selection.json",
                 "metadata": f"data/metadata/{SPLIT}.jsonl", "split": f"data/splits/{SPLIT}.txt",
                 "images": "results/confirm_freeze/images.json"}
        files.update({f"checkpoint/{k}": f"{design['checkpoint_dir']}/{k}" for k in design["checkpoint_files_sha256"]})
        write_new(out, json.dumps({"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "design_sha256": design_sha,
                                   "files": files, "sha256": {k: sha(ROOT / p) for k, p in files.items()}}, indent=1))
    print("wrote", out)


def load_inputs():
    design, design_sha = load_design()
    p = FREEZE / "inputs.json"
    if not p.exists():
        raise SystemExit("no inputs freeze: run freeze-inputs first")
    inputs = json.loads(p.read_text())
    if inputs["design_sha256"] != design_sha:
        raise SystemExit("inputs freeze is not bound to the current design freeze")
    changed = [f for k, f in inputs["files"].items() if sha(ROOT / f) != inputs["sha256"][k]]
    if changed:
        raise SystemExit(f"frozen inputs changed: {changed}")
    return design, inputs, sha(p)


# ---------------------------------------------------------------- detector inference
def inference_environment(threads):
    env = {"torch_threads": threads}
    for mod in ("numpy", "torch", "transformers", "PIL"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            env[mod] = None
    return env


def logits_digest(lg):
    return sha_bytes(np.ascontiguousarray(lg).tobytes() + str((lg.dtype.str, lg.shape)).encode())


def batch_ok(path, ids, provenance):
    """A batch is accepted only if it records exactly these scene ids and this provenance, and its logits still have
    the digest recorded when it was published (detects later corruption of the values; review 7 preparation)."""
    try:
        with np.load(path) as z:
            lg = z["logits"]
            return (json.loads(str(z["ids"])) == ids and json.loads(str(z["provenance"])) == provenance
                    and lg.shape[0] == len(ids) and str(z["logits_sha256"]) == logits_digest(lg))
    except Exception:
        return False


def read_image(s, images):
    """Reads the image bytes once, checks them against the frozen hash and decodes those same bytes."""
    import io
    from PIL import Image
    b = (ROOT / f"data/rgb/{SPLIT}/{s}.png").read_bytes()
    if sha_bytes(b) != images[s]:
        raise SystemExit(f"image of {s} differs from the inputs freeze; refusing to run inference")
    return np.asarray(Image.open(io.BytesIO(b)), dtype=np.float32) / 255


def cmd_logits(args, infer=None, env=None, _crash_after_final=False):
    with PrepareLock():
        out = FREEZE / "logits.json"
        if out.exists():
            raise SystemExit("logits already final")
        design, inputs, inputs_sha = load_inputs()
        scenes = (ROOT / inputs["files"]["scenes"]).read_text().split()
        split = (ROOT / inputs["files"]["split"]).read_text().split()
        images = json.loads((ROOT / inputs["files"]["images"]).read_text())
        position = {s: k for k, s in enumerate(split)}    # noise seed = position in the frozen split file
        di = design["detector_inference"]
        provenance = {"inputs_sha256": inputs_sha,
                      "checkpoint_files_sha256": design["checkpoint_files_sha256"],
                      "corruption": design["corruption"], "inference": di,
                      "environment": env if env is not None else inference_environment(di["torch_threads"]),
                      "code": {f: design["code_sha256"][f] for f in DETECTOR_CODE}}
        LOGITS.mkdir(parents=True, exist_ok=True)
        part = LOGITS / "partial"
        part.mkdir(exist_ok=True)
        for tmp in list(part.glob("*.tmp*")) + list(LOGITS.glob("*.tmp*")):
            tmp.unlink()                               # temporaries of a dead run (we hold the lock)
        nb = len(range(0, len(scenes), BATCH))
        todo = []
        for b in range(nb):
            ids = scenes[b * BATCH:(b + 1) * BATCH]
            f = part / f"{b:05d}.npz"
            if f.exists():
                if not batch_ok(f, ids, provenance):
                    raise SystemExit(f"{f} does not match the frozen ids/provenance (inputs, checkpoint, settings or "
                                     "environment); inspect it: batches are never reused or replaced")
            else:
                todo.append(b)
        final_npy, final_ids = LOGITS / "confirm_logits.npy", LOGITS / "confirm_ids.txt"
        if todo and (final_npy.exists() or final_ids.exists()):
            raise SystemExit("final logit files exist although batches are missing; inspect them")
        if todo:
            if infer is None:
                infer = _detector(design)
            for b in todo:
                ids = scenes[b * BATCH:(b + 1) * BATCH]
                imgs = [read_image(s, images) for s in ids]
                lg = np.asarray(infer(imgs, [position[s] for s in ids])).astype(np.float16)
                if lg.shape[0] != len(ids):
                    raise SystemExit("detector returned a wrong batch size")
                if not publish_npz(part / f"{b:05d}.npz", logits=lg, ids=np.array(json.dumps(ids)),
                                   provenance=np.array(json.dumps(provenance)),
                                   logits_sha256=np.array(logits_digest(lg))):
                    raise SystemExit(f"batch {b} appeared during this run; refusing to continue")
                print(f"  {min((b + 1) * BATCH, len(scenes))}/{len(scenes)}", flush=True)
        parts = []
        for b in range(nb):
            ids = scenes[b * BATCH:(b + 1) * BATCH]
            if not batch_ok(part / f"{b:05d}.npz", ids, provenance):
                raise SystemExit(f"batch {b} failed verification")
            with np.load(part / f"{b:05d}.npz") as z:
                parts.append(z["logits"])
        allb = np.concatenate(parts)
        ids_text = "\n".join(scenes) + "\n"
        # finalisation; also completes an interrupted earlier finalisation after verifying what it left
        if final_npy.exists():
            if not np.array_equal(np.load(final_npy), allb) or np.load(final_npy).dtype != allb.dtype:
                raise SystemExit(f"{final_npy} exists and differs from the verified batches; inspect it")
        else:
            publish_npy(final_npy, allb)
        if _crash_after_final:
            raise RuntimeError("simulated interruption during finalisation (test only)")
        if final_ids.exists():
            if final_ids.read_text() != ids_text:
                raise SystemExit(f"{final_ids} exists and differs from the frozen scene list; inspect it")
        else:
            publish_text(final_ids, ids_text)
        rec = {"finished_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "inputs_sha256": inputs_sha,
               "dir": str(LOGITS.relative_to(ROOT)), "provenance": provenance,
               "sha256": {n: sha(LOGITS / n) for n in ("confirm_logits.npy", "confirm_ids.txt")}}
        if not publish_text(out, json.dumps(rec, indent=1)):     # complete file or none (review 6, optional 3)
            raise SystemExit(f"{out} exists")
    print("logits final:", rec["sha256"])


def _detector(design):
    import torch
    from transformers import SegformerForSemanticSegmentation
    from perception.corruptions import corrupt
    from perception.dataset import MEAN, STD
    from perception.models.segformer import mirror_logit
    if checkpoint_manifest(design["checkpoint_dir"]) != design["checkpoint_files_sha256"]:
        raise SystemExit("checkpoint directory differs from the design freeze")
    torch.manual_seed(0)
    torch.set_num_threads(design["detector_inference"]["torch_threads"])
    model = SegformerForSemanticSegmentation.from_pretrained(str(ROOT / design["checkpoint_dir"])).eval()

    def infer(imgs, seeds):
        batch = [((corrupt(img, design["corruption"], seed=seed) - MEAN) / STD).transpose(2, 0, 1)
                 for img, seed in zip(imgs, seeds)]
        with torch.no_grad():
            return mirror_logit(model, torch.from_numpy(np.stack(batch).astype(np.float32))).numpy()
    return infer


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("config")
    f = sub.add_parser("freeze-design")
    f.add_argument("--i-have-written-user-approval", default=None)
    f.add_argument("--margin-m", type=float, default=None,
                   help="optional path NI margin chosen by the user (metres); omit for no NI hypothesis")
    f.add_argument("--path-bound-m", type=float, required=True, help="clipping bound chosen by the user (metres)")
    f.add_argument("--safety-weight", type=float, required=True,
                   help="initial share of alpha for Part A (collision); Part B (path) receives the rest")
    f.add_argument("--n", type=int, required=True, help="eligible mirror scenes (3000 or 4000)")
    f.add_argument("--free", type=int, default=200)
    f.add_argument("--detector-threads", type=int, default=6)
    sub.add_parser("scene-list")
    sub.add_parser("freeze-inputs")
    sub.add_parser("logits")
    args = ap.parse_args()
    {"config": cmd_config, "freeze-design": cmd_freeze_design, "scene-list": cmd_scene_list,
     "freeze-inputs": cmd_freeze_inputs, "logits": cmd_logits}[args.cmd](args)


if __name__ == "__main__":
    main()

# Freezes the configurations for the final held-out evaluation. Nothing is evaluated here: the script only reads
# metadata, validation results and file contents (for checksums).
#   python -m experiments.heldout.freeze        -> results/heldout_freeze/{FROZEN.md, frozen.json, scenes.txt, manifest.txt}
# It refuses to run twice.
import csv
import glob
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from experiments.U1.u1_config import stratum, t_fit

OUT = Path("results/heldout_freeze")
if OUT.exists():
    raise SystemExit(f"{OUT} already exists; the freeze is never overwritten")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


# scenes: every test scene with a mirror that no planning run has touched, plus 100 mirror-free ones
used = set()
for f in glob.glob("results/E*/**/per_scene.csv", recursive=True):
    used |= {r["scene"] for r in csv.DictReader(open(f))}
test = [json.loads(l) for l in open("data/metadata/test.jsonl")]
fresh = [r for r in test if r["scene_id"] not in used]
mirror = [r["scene_id"] for r in fresh if r["has_mirror"]]
free = [r["scene_id"] for r in fresh if not r["has_mirror"]]
free = set(np.random.default_rng(360).choice(free, 100, replace=False))
scenes = [r["scene_id"] for r in fresh if r["scene_id"] in free or r["has_mirror"]]
kinds = [stratum(r) for r in fresh if r["scene_id"] in set(scenes)]

# lambda chosen by the U1 rule on validation (DESIGN.md); read from the U1 table, not refitted
sel = list(csv.DictReader(open("results/U1/tables/selected.csv")))
lam = {}
for r in sel:
    lam.setdefault(r["condition"], {}).update({r["A"]: float(r["lam_A"]), r["B"]: float(r["lam_B"])})
methods = ["M2D@0.05", "B3D@0.05", "B3A@0.5", "M2A@0.5"]
offsets = json.loads(Path("results/U1/geometry/decoupled_offsets.json").read_text())["conditions"]
conditions = ["noise_0.05", "blur_2", "clean"]
code = sorted(str(p) for d in ["trajectory_planner", "planning", "guidance", "geometry", "perception", "calibration", "experiments/E2_baselines", "experiments/U1"]
              for p in Path(d).rglob("*.py"))
frozen = {
    "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    "detector": {"checkpoint": "checkpoints/segformer_seed0/best", "sha256": sha("checkpoints/segformer_seed0/best/model.safetensors"), "temperature": t_fit()},
    "methods": {"main": "M2D@0.05", "baselines": ["B3D@0.05", "B3A@0.5", "M2A@0.5"], "references": ["B1", "B0"]},
    "selected_lambda": {c: {m: lam[c][m] for m in methods} for c in conditions},
    "lambda_grid": [0.5, 1, 2],
    "decoupled_fallback_shift": {c: offsets[c]["fallback_shift"] for c in conditions},
    "sampler": {"steps": 500, "paths_per_scene": 16, "seed": "position of the scene in scenes.txt", "prior": "trajectory_planner defaults"},
    "conditions": conditions,
    "n_scenes": {"total": len(scenes), **{k: kinds.count(k) for k in ["floor", "raised", "free"]}},
    "test_scenes_already_used_for_planning": len({r["scene_id"] for r in test} & used),
    "code_sha256": {p: sha(p) for p in code},
}
OUT.mkdir(parents=True)
(OUT / "scenes.txt").write_text("\n".join(scenes) + "\n")
frozen["scenes_sha256"] = sha(OUT / "scenes.txt")
(OUT / "frozen.json").write_text(json.dumps(frozen, indent=1))

# checksums of everything already finished, so later runs can be shown not to have changed it
keep = sorted(p for p in Path("results").rglob("*") if p.is_file() and "_to_delete" not in p.parts and p.name not in ("report.html",) and OUT not in p.parents and not p.name.startswith("."))
(OUT / "manifest.txt").write_text("".join(f"{sha(p)}  {p}\n" for p in keep))

rows = [f"| {m} | " + " | ".join(f"{lam[c][m]:g}" for c in conditions) + " |" for m in methods]
(OUT / "FROZEN.md").write_text("\n".join([
    "# Frozen configurations for the held-out evaluation", "",
    f"Frozen {frozen['frozen_at']}, before the causal ablation and the benchmark. The held-out evaluation has not been run. "
    "Nothing in the ablation may change this file.", "",
    "## Methods", "",
    "- **Main:** M2D@0.05 (probability weights, columns above 0.05, contact rows from the 0.5 level).",
    "- **Baselines:** B3D@0.05 (binary, same cells), B3A@0.5 (binary, the usual cutoff), M2A@0.5 (probability weights, usual cutoff).",
    "- **References:** B1 (no perception), B0 (true mirror position).",
    f"- **Detector:** fine-tuned SegFormer-B0, seed 0, temperature {t_fit():.4f} (fitted on clean validation images).",
    "- **Sampler:** 500 steps, 16 paths per scene, seed = position of the scene in `scenes.txt`.",
    f"- **Row offsets for D methods:** " + ", ".join(f"{c} {offsets[c]['fallback_shift']:g}" for c in conditions) + ".", "",
    "## Guidance strength", "", "Every method runs at lambda 0.5, 1 and 2. The value picked by the U1 rule on validation:", "",
    "| method | " + " | ".join(conditions) + " |", "|---|---|---|---|"] + rows + ["",
    "## Scenes", "",
    f"{len(scenes)} test scenes: {kinds.count('floor')} floor-contact, {kinds.count('raised')} raised, {kinds.count('free')} mirror-free. "
    f"They are all the test scenes with a mirror that no planning run has used, plus 100 mirror-free ones drawn with seed 360. "
    f"{frozen['test_scenes_already_used_for_planning']} test scenes were already used in E2 to E5 and are left out. Scenes whose goal lies inside the mirror footprint are dropped from collision rates, as in U1.", "",
    "Image noise for test image k of the split uses seed k, the same rule as on validation.", "",
    "## Intended comparisons", "",
    "Collision difference at 0.25 m of extra path, same estimator and bootstrap as U1, strata weighted by their share of these scenes.", "",
    "1. Noise 0.05, M2D@0.05 vs B3D@0.05 (repeats U1 test P2).",
    "2. Noise 0.05, M2D@0.05 vs B3A@0.5 (the usual binary method).", "",
    "Holm over these two. Blur 2, clean images, M2A@0.5 and the selected lambdas are secondary.", "",
    "## Checksums", "", "`frozen.json` holds SHA-256 checksums of the checkpoint, the scene list and all method code. `manifest.txt` holds those of every finished result."]) + "\n")
print((OUT / "FROZEN.md").read_text())
print(len(keep), "result files in the manifest")

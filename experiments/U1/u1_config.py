# Settings shared by the full U1 driver, the geometry check and the analysis (design: experiments/U1/DESIGN.md).
import json
from pathlib import Path

import numpy as np

OUT = Path("results/U1")
LOGITS = Path("outputs/audit_seed0")
CONDITIONS = ["clean", "noise_0.05", "blur_2", "blur_4"]
LAMBDAS = [0.3, 0.5, 1, 2, 3, 5, 10]
M1_EXTRA = [30, 100]
# A = coupled support (geometry from the support level), D = decoupled (geometry from the 0.5 level)
METHODS = ["B3A@0.5", "M2A@0.5", "M1A@0.5", "B3D@0.05", "M2D@0.05", "M2A@0.05"]
CHECK_1000 = [("blur_2", m, lam) for m in ["M2A@0.5", "B3D@0.05", "M2D@0.05"] for lam in [1, 3, 10]]
N_PER_STRATUM = {"floor": 80, "raised": 80, "free": 40}
SCENE_SEED = 1207


def stratum(r):
    if not r["has_mirror"]:
        return "free"
    return "floor" if r["mirror"]["bottom_z"] == 0 else "raised"


def val_rows():
    return [json.loads(l) for l in open("data/metadata/val.jsonl")]


def make_scene_list():
    # seeded random sample within each stratum, pilot scenes excluded; kept in file order
    path = OUT / "scenes.txt"
    if path.exists():
        return path.read_text().split()
    pilot = set(Path("results/U1_pilot/scenes.txt").read_text().split())
    rows = [r for r in val_rows() if r["scene_id"] not in pilot]
    rng = np.random.default_rng(SCENE_SEED)
    chosen = set()
    for name, n in N_PER_STRATUM.items():
        ids = [r["scene_id"] for r in rows if stratum(r) == name]
        chosen |= set(rng.choice(ids, n, replace=False))
    ids = [r["scene_id"] for r in rows if r["scene_id"] in chosen]
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(ids) + "\n")
    return ids


def t_fit():
    return json.loads(Path("results/E1/e1_metrics.json").read_text())["seed0"]["temperature"]

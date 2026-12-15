# Shared by the ablation scripts (design: experiments/U1_ablation/DESIGN.md).
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.U1.u1_config import LOGITS, stratum, t_fit, val_rows
from geometry.projection.camera import Camera
from geometry.projection.floor_projection import P_MAX, decoupled_map, support_level
from guidance.method_2_pixel_uncertainty.log_survival import support_cells

U1 = Path("results/U1")
OUT = Path("results/U1_ablation")
COND = "noise_0.05"
THRESHOLD = 0.9
ARMS = ["binary", "low_muted", "uniform", "probabilistic", "high_muted"]
LAMBDAS = [0.5, 1, 2]
FIVE = ["val_010166", "val_010429", "val_010392", "val_010070", "val_010164"]
BINARY_WINS = ["val_010386", "val_010399", "val_010206", "val_010091", "val_010250"]
V0 = np.log1p(-P_MAX)

scenes = (U1 / "scenes.txt").read_text().split()
meta = {r["scene_id"]: r for r in val_rows()}
_b1 = pd.read_csv(U1 / "runs/none/B1/lam0_steps500/per_scene.csv").set_index("scene")
eligible = [s for s in scenes if meta[s]["has_mirror"] and not bool(_b1.goal_blocked[s])]
strata = {s: stratum(meta[s]) for s in eligible}
T = t_fit()
LO, HI = support_level(T, 0.05), support_level(T, 0.5)
SHIFT = json.loads((U1 / "geometry" / "decoupled_offsets.json").read_text())["conditions"][COND]["fallback_shift"]
_index = {s: i for i, s in enumerate((LOGITS / COND / "val_ids.txt").read_text().split())}
_logits = np.load(LOGITS / COND / "val_logits.npy", mmap_mode="r")


def seed_of(sid):
    return scenes.index(sid)


def segment(sid):
    return np.array(meta[sid]["mirror"]["floor_segment"])


def cells(sid):
    """Cell centres and detector confidence p of every supported cell (the same cells for every arm)."""
    l = np.asarray(_logits[_index[sid]], np.float32)
    p, s, _ = decoupled_map(l, Camera.from_metadata(meta[sid]["camera"]), T, LO, HI, SHIFT)
    centers, log1mp = support_cells(p, s)
    return centers, p[s], log1mp


def cell_values(arm, p, log1mp, alpha=None):
    low = p < THRESHOLD
    full = np.full(len(p), V0)
    if arm == "binary":
        return full
    if arm == "probabilistic":
        return log1mp
    if arm == "low_muted":
        return np.where(low, log1mp, full)
    if arm == "high_muted":
        return np.where(low, full, log1mp)
    if arm == "uniform":
        return alpha * full
    raise ValueError(arm)


def alphas():
    return pd.read_csv(OUT / "gradients.csv").set_index("scene").alpha.to_dict()

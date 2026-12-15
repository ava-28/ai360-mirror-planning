# Mechanism diagnostics for U1 (DESIGN.md, "Mechanism analyses"). Needs the B1 run (its trajectories).
#   python -m experiments.U1.mechanisms_u1 --cond blur_2        (one condition per call; or no --cond for all)
# For every scene the guidance fields of all methods are evaluated on the same 16 B1 trajectories, so they are
# compared at identical points. Writes results/U1/mechanisms/{fields_<cond>.csv, columns_<cond>.csv}.
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from experiments.U1.u1_config import CONDITIONS, LOGITS, OUT, stratum, t_fit, val_rows
from geometry.projection.camera import Camera
from geometry.projection.floor_projection import (P_MAX, column_points, decoupled_columns, decoupled_map, sigmoid,
                                                  support_level, supported_columns, supported_map)
from guidance.method_2_pixel_uncertainty.log_survival import log_survival, log_survival_grad, support_cells

parser = argparse.ArgumentParser()
parser.add_argument("--cond", default=None)
args = parser.parse_args()

MECH = OUT / "mechanisms"
MECH.mkdir(parents=True, exist_ok=True)
T = t_fit()
LO, HI = support_level(T, 0.05), support_level(T, 0.5)
shifts = __import__("json").loads((OUT / "geometry" / "decoupled_offsets.json").read_text())["conditions"]
scenes = (OUT / "scenes.txt").read_text().split()
meta = {r["scene_id"]: r for r in val_rows()}
b1 = np.load(OUT / "runs" / "none" / "B1" / "lam0_steps500" / "trajectories.npz")


def fields(l, cam, cond):
    """centers and per-cell values (what multiplies w_c) for each method, plus p on the support."""
    out = {}
    for name, (lo, decoupled) in {"0.5": (HI, False), "0.05D": (LO, True), "0.05A": (LO, False)}.items():
        for hard in (True, False):
            if decoupled:
                p, s, _ = decoupled_map(l, cam, T, lo, HI, shifts[cond]["fallback_shift"], hard=hard)
            else:
                p, s = supported_map(l, cam, T, lo, hard=hard)
            centers, log1mp = support_cells(p, s)
            if hard:
                out[f"B3_{name}"] = (centers, log1mp, p[s])
            else:
                out[f"M2_{name}"] = (centers, log1mp, p[s])
                out[f"M1_{name}"] = (centers, -p[s], p[s])
    return out


def range_error(pts, cam_xy, seg):
    a, b = np.array(seg)
    t = np.clip((pts - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    near = a + t[:, None] * (b - a)
    return np.linalg.norm(pts - cam_xy, axis=1) - np.linalg.norm(near - cam_xy, axis=1)


PAIRS = [("M2_0.5", "B3_0.5"), ("M2_0.05D", "B3_0.05D"), ("M1_0.5", "M2_0.5")]
for cond in ([args.cond] if args.cond else CONDITIONS):
    ids = (LOGITS / cond / "val_ids.txt").read_text().split()
    index = {s: i for i, s in enumerate(ids)}
    L = np.load(LOGITS / cond / "val_logits.npy", mmap_mode="r")
    frows, crows = [], []
    for sid in scenes:
        r = meta[sid]
        l = np.asarray(L[index[sid]], np.float32)
        cam = Camera.from_metadata(r["camera"])
        tau = b1[f"{sid}/B1"].astype(float)
        row = {"condition": cond, "scene": sid, "stratum": stratum(r)}
        # detector uncertainty on the true mirror pixels
        mask = np.array(Image.open(f"data/masks/val/{sid}.png")) > 127
        q = sigmoid(l / T)
        row["uncertain_share"] = float(((q[mask] > 0.05) & (q[mask] < 0.95)).mean()) if mask.any() else np.nan
        row["mean_q_mirror"] = float(q[mask].mean()) if mask.any() else np.nan
        g = {}
        for name, (centers, values, p) in fields(l, cam, cond).items():
            if len(centers):
                g[name] = log_survival_grad(tau, centers, values)
                row[f"cost_{name}"] = float(log_survival(tau, centers, values).mean())
            else:
                g[name] = np.zeros_like(tau)
                row[f"cost_{name}"] = 0.0
            row[f"norm_{name}"] = float(np.median(np.linalg.norm(g[name].reshape(len(tau), -1), axis=1)))
            row[f"cells_{name}"] = len(centers)
            if name.startswith("M2") and len(p):
                row[f"cap_share_{name}"] = float((p >= P_MAX - 1e-9).mean())
                row[f"mean_p_{name}"] = float(p.mean())
        # how much of the decoupled 0.05 field comes from cells that only low-only columns reach
        _, s_half = supported_map(l, cam, T, HI)
        X, Y = np.meshgrid(*(2 * [-4.0 + (np.arange(400) + 0.5) * 0.02]))
        for hard, name in [(True, "B3_0.05D"), (False, "M2_0.05D")]:
            p, s, _ = decoupled_map(l, cam, T, LO, HI, shifts[cond]["fallback_shift"], hard=hard)
            low = s & ~s_half
            row[f"low_cells"] = int(low.sum())
            if low.any() and np.linalg.norm(g[name]) > 1e-12:
                centers = np.stack([X[low], Y[low]], axis=1)
                g_low = log_survival_grad(tau, centers, np.log1p(-p[low]))
                row[f"low_share_{name}"] = float(np.linalg.norm(g_low) / np.linalg.norm(g[name]))
                d = np.sqrt(((tau.reshape(-1, 1, 2) - centers[None]) ** 2).sum(-1)).min(0)
                row["low_cells_near_path"] = int((d < 0.3).sum())
        for a, b in PAIRS:
            ga, gb = g[a].ravel(), g[b].ravel()
            na, nb = np.linalg.norm(ga), np.linalg.norm(gb)
            key = f"{a}_vs_{b}"
            if na > 1e-9 and nb > 1e-9:
                c = ga @ gb / (gb @ gb)
                row[f"cos_{key}"] = float(ga @ gb / (na * nb))
                row[f"ratio_{key}"] = float(na / nb)
                row[f"resid_{key}"] = float(np.linalg.norm(ga - c * gb) / na)
        frows.append(row)
        # per-column confidence against localization error (mirror scenes)
        if r["has_mirror"]:
            for variant, (ok, rows) in {"0.5": supported_columns(l, HI)[:2],
                                        "0.05D": decoupled_columns(l, LO, HI, shifts[cond]["fallback_shift"])[:2]}.items():
                cols, pts = column_points(ok, rows, cam)
                err = range_error(pts, np.array(cam.pos[:2]), r["mirror"]["floor_segment"])
                top = l.max(0)
                for u, e in zip(cols, err):
                    crows.append({"condition": cond, "scene": sid, "stratum": stratum(r), "variant": variant,
                                  "column": int(u), "p": float(sigmoid(top[u] / T)), "range_error": float(e),
                                  "low_only": int(top[u] <= HI)})
    pd.DataFrame(frows).to_csv(MECH / f"fields_{cond}.csv", index=False)
    pd.DataFrame(crows).to_csv(MECH / f"columns_{cond}.csv", index=False)
    print(cond, "done", flush=True)

"""Shared style, colours and read-only data access for the README and documentation figures.

The figure scripts in this folder never write into the data root. They read the stored confirmatory records (kept
private until the project is final, so they run only where those records exist) and write figures to --out.
Run from the repository root, for example:
    python -m experiments.visualization.results_figures --data-root /path/to/private/AI360 --out docs/figures
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------- colours (Okabe-Ito based, colourblind-safe)
METHODS = ["B1", "B3A@0.5", "M2A@0.5", "B3D@0.05", "M2D@0.05"]
SHORT = {"B1": "B1", "B3A@0.5": "B3A", "M2A@0.5": "M2A", "B3D@0.05": "B3D", "M2D@0.05": "M2D"}
LONG = {"B1": "B1 unguided", "B3A@0.5": "B3A binary", "M2A@0.5": "M2A probability",
        "B3D@0.05": "B3D binary, decoupled", "M2D@0.05": "M2D probability, decoupled"}
COLOR = {"B1": "#8F8F8F", "B3A@0.5": "#E69F00", "M2A@0.5": "#0072B2", "B3D@0.05": "#A35A00", "M2D@0.05": "#56B4E9"}
MARKER = {"B1": "D", "B3A@0.5": "o", "M2A@0.5": "o", "B3D@0.05": "s", "M2D@0.05": "s"}
DARK = {"B3A@0.5": "#9C6B00", "M2D@0.05": "#1F7BAE"}      # text shades with 4.5:1 contrast on white
TRUE_MIRROR = "#000000"     # ground-truth mirror base: evaluation only, never seen by the planner
MAP_CMAP = "Purples"        # floor guidance maps
PROB_CMAP = "viridis"       # image-space probabilities
GREY_TEXT = "#5A5A5A"
STAGE = {"perception": "#DCEAF6", "calibration": "#DDF1EA", "geometry": "#FBEBD3",
         "guidance": "#F4E1EC", "planning": "#E6EEF8", "evaluation": "#ECECEC"}
STAGE_EDGE = {"perception": "#3E7CB1", "calibration": "#2E8B6E", "geometry": "#B07A1E",
              "guidance": "#A0507E", "planning": "#4C6FA5", "evaluation": "#6B6B6B"}


def style(base=8):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": base, "axes.labelsize": base, "axes.titlesize": base,
        "legend.fontsize": base - 1, "xtick.labelsize": base - 1.5, "ytick.labelsize": base - 1.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.direction": "out", "ytick.direction": "out",
        "axes.titlelocation": "left", "axes.titleweight": "regular", "legend.frameon": False,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.pad_inches": 0.06,
        "svg.fonttype": "none", "pdf.fonttype": 42, "image.interpolation": "nearest",
    })


def args(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data-root", required=True, type=Path,
                   help="research folder holding the stored confirmatory records (read only)")
    p.add_argument("--out", required=True, type=Path, help="output folder for figures")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    return a


# ---------------------------------------------------------------- read-only data access
class Data:
    def __init__(self, root):
        self.root = Path(root)
        self.design = json.loads((self.root / "results/confirm_freeze/design.json").read_text())
        self.selection = json.loads((self.root / "results/confirm_freeze/scene_selection.json").read_text())
        self.T = self.design["temperature"]
        self.shift = self.design["decoupled_shift"]
        self.scenes = (self.root / "results/confirm_freeze/scenes.txt").read_text().split()
        lg = self.root / "outputs/confirm_seed0/noise_0.05"
        self._ids = (lg / "confirm_ids.txt").read_text().split()
        self._row = {s: i for i, s in enumerate(self._ids)}
        self._logits = np.load(lg / "confirm_logits.npy", mmap_mode="r")
        split = (self.root / "data/splits/confirm.txt").read_text().split()
        self.noise_seed = {s: k for k, s in enumerate(split)}      # detector noise seed = position in the split file
        self.meta = {}
        for line in open(self.root / "data/metadata/confirm.jsonl"):
            r = json.loads(line)
            self.meta[r["scene_id"]] = r
        self.n_mirror = self.selection["eligible_positions"][1]

    def analysis(self):
        return json.loads((self.root / "results/confirm/analysis/analysis.json").read_text())

    def logits(self, sid):
        return np.asarray(self._logits[self._row[sid]], dtype=np.float32)

    def record(self, pos):
        return np.load(self.root / f"results/confirm/planning/scenes/{pos:05d}_{self.scenes[pos]}.npz")

    def rgb(self, sid):
        from PIL import Image
        return np.asarray(Image.open(self.root / f"data/rgb/confirm/{sid}.png"), dtype=np.float32)[..., :3] / 255

    def mask(self, sid):
        from PIL import Image
        return np.asarray(Image.open(self.root / f"data/masks/confirm/{sid}.png")) > 127

    def noisy(self, sid):
        """The detector's input: the clean render with the frozen corruption (noise std 0.05, seeded)."""
        from perception.corruptions import corrupt
        return corrupt(self.rgb(sid), self.design["corruption"], seed=self.noise_seed[sid])

    @lru_cache(maxsize=1)
    def per_scene(self):
        """Per-scene means from the full-precision records: collision rate and mean path (m), eligible scenes."""
        n = self.n_mirror
        C = {m: np.empty(n) for m in METHODS}
        L = {m: np.empty(n) for m in METHODS}
        hits = {m: np.empty(n, int) for m in METHODS}
        floor = np.empty(n, bool)
        for pos in range(n):
            z = self.record(pos)
            for m in METHODS:
                c = z[f"{m}/collided"]
                C[m][pos], hits[m][pos] = c.mean(), c.sum()
                L[m][pos] = z[f"{m}/path_length"].mean()
            floor[pos] = self.meta[self.scenes[pos]]["mirror"]["bottom_z"] == 0
        return C, L, hits, floor


def bootstrap_mean_ci(x, n_boot=10_000, seed=0, level=0.95):
    """Whole-scene percentile bootstrap of a mean (descriptive). Same resampled scene sets for every call."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    b = x[idx].mean(1)
    a = (1 - level) / 2
    return float(x.mean()), float(np.quantile(b, a)), float(np.quantile(b, 1 - a))


def save(fig, out, name, svg=False):
    out = Path(out)
    fig.savefig(out / f"{name}.png")
    if svg:
        fig.savefig(out / f"{name}.svg")
    plt.close(fig)


def floor_axes(ax, xlim=(-2.6, 2.6), ylim=(-2.0, 3.3), ticks=True):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)
    if ticks:
        ax.set_xticks([-2, 0, 2])
        ax.set_yticks([-2, 0, 2])
    else:
        ax.set_xticks([])
        ax.set_yticks([])


def draw_floor_map(ax, p, support, binary=False, alpha=0.9, zorder=1):
    from geometry.projection.floor_projection import GRID_MIN
    ext = [GRID_MIN, -GRID_MIN, GRID_MIN, -GRID_MIN]
    vals = np.where(support, 1.0 if binary else p, np.nan)
    return ax.imshow(np.ma.masked_invalid(vals), origin="lower", extent=ext, cmap=MAP_CMAP, vmin=0, vmax=1,
                     alpha=alpha, zorder=zorder, interpolation="nearest")


def draw_true_mirror(ax, meta, lw=2.6, zorder=6):
    a, b = np.array(meta["mirror"]["floor_segment"])
    ax.plot([a[0], b[0]], [a[1], b[1]], color="white", lw=lw + 2.2, solid_capstyle="butt", zorder=zorder)
    ax.plot([a[0], b[0]], [a[1], b[1]], color=TRUE_MIRROR, lw=lw, solid_capstyle="butt", zorder=zorder + 0.1)


def draw_start_goal(ax, ms=4.5, zorder=8):
    from trajectory_planner import trajectory as tr
    ax.plot(*tr.START, "o", color="black", mec="white", mew=0.8, ms=ms, zorder=zorder)
    ax.plot(*tr.GOAL, "*", color="black", mec="white", mew=0.6, ms=ms * 1.9, zorder=zorder)


def draw_paths(ax, taus, method, lw=0.8, alpha=0.75, zorder=3, **kw):
    for t in taus:
        ax.plot(t[:, 0], t[:, 1], color=COLOR[method], lw=lw, alpha=alpha, zorder=zorder,
                solid_capstyle="round", **kw)

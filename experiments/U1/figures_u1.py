# Mechanism summary and the remaining U1 figures (after analyze_u1 and mechanisms_u1).
#   python -m experiments.U1.figures_u1
# Writes results/U1/mechanisms.md and results/U1/figures/{guidance_fields, effect_vs_uncertainty,
# confidence_vs_location, examples}.png
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from experiments.U1.u1_config import CONDITIONS, LOGITS, OUT, stratum, t_fit, val_rows
from geometry.projection.camera import Camera
from geometry.projection.floor_projection import decoupled_map, support_level
from perception.corruptions import corrupt

MECH, FIGS = OUT / "mechanisms", OUT / "figures"
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight",
                     "legend.frameon": False, "axes.titlelocation": "left"})
T = t_fit()
LO, HI = support_level(T, 0.05), support_level(T, 0.5)
shifts = json.loads((OUT / "geometry" / "decoupled_offsets.json").read_text())["conditions"]
scenes = (OUT / "scenes.txt").read_text().split()
meta = {r["scene_id"]: r for r in val_rows()}
F = pd.concat([pd.read_csv(MECH / f"fields_{c}.csv") for c in CONDITIONS])
Ccols = pd.concat([pd.read_csv(MECH / f"columns_{c}.csv") for c in CONDITIONS])
sel = pd.read_csv(OUT / "tables" / "selected.csv")
lines = ["# U1 mechanism diagnostics (exploratory)", "",
         "Guidance fields are evaluated on the same 16 B1 trajectories per scene for every method. "
         "g = gradient of sum_c w_c v_c (the surrogate log-survival cost for B3 and M2, the linear soft cost for M1).", ""]

# 1. how close probability weighting is to binary weighting
lines += ["## 1. Probability weighting vs binary weighting at identical support", "",
          "Per scene with a non-zero field: cosine between g_M2 and g_B3, norm ratio ||g_M2|| / ||g_B3|| (median and "
          "spread across scenes), residual after the best scalar multiple, and the share of supported cells whose p is "
          "at the P_MAX cap.", "",
          "| condition | support | scenes | median cosine | share cosine > 0.99 | median ratio | ratio IQR | median residual | cells at cap | mean p |",
          "|---|---|---|---|---|---|---|---|---|---|"]
for cond in CONDITIONS:
    for sup in ["0.5", "0.05D"]:
        d = F[F.condition == cond]
        k = f"M2_{sup}_vs_B3_{sup}"
        x = d.dropna(subset=[f"cos_{k}"])
        if not len(x):
            continue
        lines.append(f"| {cond} | {sup} | {len(x)} | {x[f'cos_{k}'].median():.3f} | {(x[f'cos_{k}'] > 0.99).mean():.0%} | "
                     f"{x[f'ratio_{k}'].median():.3f} | {x[f'ratio_{k}'].quantile(.25):.3f} to {x[f'ratio_{k}'].quantile(.75):.3f} | "
                     f"{x[f'resid_{k}'].median():.3f} | {d[f'cap_share_M2_{sup}'].mean():.0%} | {d[f'mean_p_M2_{sup}'].mean():.3f} |")

# 2. effective guidance strength
lines += ["", "## 2. Field size (effective guidance strength)", "",
          "Median over scenes with any supported cell of the per-scene median ||g|| on the B1 trajectories.", "",
          "| condition | " + " | ".join(["B3 0.5", "M2 0.5", "M1 0.5", "B3 0.05D", "M2 0.05D", "M2 0.05A"]) + " |",
          "|---|---|---|---|---|---|---|"]
names = ["B3_0.5", "M2_0.5", "M1_0.5", "B3_0.05D", "M2_0.05D", "M2_0.05A"]
for cond in CONDITIONS:
    d = F[F.condition == cond]
    lines.append(f"| {cond} | " + " | ".join(f"{d.loc[d[f'cells_{m}'] > 0, f'norm_{m}'].median():.3g}" for m in names) + " |")

# 3. confidence on mislocated columns (floor-contact scenes)
lines += ["", "## 3. Does the detector give lower confidence to mislocated columns? (floor-contact scenes)", "",
          "| condition | columns | mean p, error <= 0.5 m | mean p, error > 0.5 m | share > 0.5 m | Spearman(p, abs. error) |",
          "|---|---|---|---|---|---|"]
for cond in CONDITIONS:
    d = Ccols[(Ccols.condition == cond) & (Ccols.stratum == "floor") & (Ccols.variant == "0.05D")]
    if len(d) < 10:
        continue
    far = d.range_error.abs() > 0.5
    rho = d.p.rank().corr(d.range_error.abs().rank())          # Spearman
    lines.append(f"| {cond} | {len(d)} | {d.p[~far].mean():.3f} | {d.p[far].mean() if far.any() else float('nan'):.3f} | "
                 f"{far.mean():.0%} | {rho:+.2f} |")


lines += ["", "Split by column type (decoupled 0.05, floor-contact scenes): shared columns pass 0.5, low-only columns pass only 0.05.", "",
          "| condition | type | columns | mean p | median abs. error (m) | share > 0.5 m |", "|---|---|---|---|---|---|"]
for cond in CONDITIONS:
    d = Ccols[(Ccols.condition == cond) & (Ccols.stratum == "floor") & (Ccols.variant == "0.05D")]
    for lo, name in [(0, "shared"), (1, "low-only")]:
        x = d[d.low_only == lo]
        if len(x):
            lines.append(f"| {cond} | {name} | {len(x)} | {x.p.mean():.3f} | {x.range_error.abs().median():.3f} | "
                         f"{(x.range_error.abs() > 0.5).mean():.0%} |")


# 4. per-scene effects against detector uncertainty
def per_scene(cond, method, lam):
    """per-scene collision rate (NaN for mirror-free and goal-blocked scenes) and path length"""
    d = OUT / "runs" / cond / method.replace("@", "_pi") / f"lam{lam:g}_steps500"
    df = pd.read_csv(d / "per_trajectory.csv")
    g = df.groupby("scene")
    coll = g.collided.mean().where(~g.goal_blocked.first().astype(bool))
    return coll.reindex(scenes), g.path_length.mean().reindex(scenes)


fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
lines += ["", "## 4. Per-scene effect against detector uncertainty (selected lambdas)", "",
          "Detector uncertainty = share of true mirror pixels with 0.05 < q < 0.95. Scenes split into thirds of it.", "",
          "| comparison | condition | low third | middle third | high third |", "|---|---|---|---|---|"]
for ax, (A, B, title) in zip(axes, [("M2D@0.05", "B3D@0.05", "H1a: M2D vs B3D"), ("M2D@0.05", "M2A@0.5", "H1b: M2D vs M2A@0.5")]):
    allx, ally = [], []
    for cond, mk in zip(CONDITIONS, "os^D"):
        s = sel[(sel.condition == cond) & (sel.A == A) & (sel.B == B)]
        if not len(s):
            continue
        cA, _ = per_scene(cond, A, s.lam_A.iloc[0])
        cB, _ = per_scene(cond, B, s.lam_B.iloc[0])
        d = F[F.condition == cond].set_index("scene")
        x = d.uncertain_share.reindex(scenes)
        y = (cA - cB)
        ok = x.notna() & y.notna()
        ax.plot(x[ok], 100 * y[ok], mk, ms=2.5, alpha=0.45, label=f"{cond} (lambda {s.lam_A.iloc[0]:g} vs {s.lam_B.iloc[0]:g})")
        allx += list(x[ok]); ally += list(y[ok])
        third = pd.qcut(x[ok].rank(method="first"), 3, labels=False)     # thirds by rank, so ties split evenly
        bins = [y[ok][third == k] for k in range(3)]
        lines.append(f"| {A} vs {B} | {cond} | " + " | ".join(f"{100 * b.mean():+.1f} pp (n {len(b)})" for b in bins) + " |")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xlabel("detector uncertainty on the mirror")
    ax.set_title(title)
axes[0].set_ylabel("collision difference per scene (pp)")
axes[1].legend(fontsize=6, loc="lower right")
fig.tight_layout()
fig.savefig(FIGS / "effect_vs_uncertainty.png")
plt.close(fig)

# 4b. where the H1a difference comes from: the share of the decoupled field made by low-only cells
lines += ["", "## 4b. Share of the decoupled 0.05 field that comes from low-only cells (on the B1 trajectories)", "",
          "Ratio ||g from cells reached only by low-only columns|| / ||g of the whole decoupled map||, per scene; "
          "binary weighting gives those cells the full log(1 - P_MAX) = -6.9, probability weighting log(1 - p).", "",
          "| condition | scenes | low-only cells per scene | of them within 0.3 m of a B1 path | median share, binary | median share, probabilistic |",
          "|---|---|---|---|---|---|"]
for cond in CONDITIONS:
    d = F[F.condition == cond]
    x = d.dropna(subset=["low_share_B3_0.05D"])
    lines.append(f"| {cond} | {len(x)} | {d.low_cells.mean():.0f} | {d.low_cells_near_path.fillna(0).mean():.0f} | "
                 f"{x['low_share_B3_0.05D'].median():.2f} | {x['low_share_M2_0.05D'].median():.2f} |")

# 5. extra columns: H1b per scene against the number of low-only columns
lines += ["", "## 5. H1b per scene against the number of low-only columns (selected lambdas)", "",
          "| condition | scenes without low-only columns | with 1-5 | with > 5 |", "|---|---|---|---|"]
for cond in CONDITIONS:
    s = sel[(sel.condition == cond) & (sel.A == "M2D@0.05") & (sel.B == "M2A@0.5")]
    if not len(s):
        continue
    cA, _ = per_scene(cond, "M2D@0.05", s.lam_A.iloc[0])
    cB, _ = per_scene(cond, "M2A@0.5", s.lam_B.iloc[0])
    cols = pd.read_csv(OUT / "runs" / cond / "M2D_pi0.05" / f"lam{s.lam_A.iloc[0]:g}_steps500" / "columns.csv")
    nlow = cols.set_index("scene").n_low_only.reindex(scenes).fillna(0)
    y = (cA - cB)
    ok = y.notna()
    out = []
    for m in [nlow == 0, (nlow >= 1) & (nlow <= 5), nlow > 5]:
        v = y[ok & m]
        out.append(f"{100 * v.mean():+.1f} pp (n {len(v)})" if len(v) else "none")
    lines.append(f"| {cond} | " + " | ".join(out) + " |")

# figure: field similarity and size
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
ax = axes[0]
for i, cond in enumerate(CONDITIONS):
    for j, (sup, col) in enumerate([("0.5", "#0072B2"), ("0.05D", "#009E73")]):
        k = f"M2_{sup}_vs_B3_{sup}"
        x = F.loc[F.condition == cond, f"ratio_{k}"].dropna()
        if len(x):
            pos = i + (j - 0.5) * 0.3
            ax.plot(pos + 0.05 * np.random.default_rng(i).standard_normal(len(x)), x, ".", ms=2, alpha=0.4, color=col)
            ax.plot([pos - 0.12, pos + 0.12], [x.median()] * 2, color="k", lw=1.5)
ax.set_xticks(range(4), CONDITIONS)
ax.set_ylabel("||g_M2|| / ||g_B3|| per scene")
ax.set_yscale("log")
ax.set_title("Weighting rescales the field")
ax.plot([], [], ".", color="#0072B2", label="support 0.5"); ax.plot([], [], ".", color="#009E73", label="support 0.05, decoupled")
ax.legend(fontsize=6, loc="lower left")
ax = axes[1]
for j, (m, col) in enumerate(zip(names, ["#000000", "#0072B2", "#56B4E9", "#D55E00", "#009E73", "#E69F00"])):
    vals = [F.loc[(F.condition == c) & (F[f"cells_{m}"] > 0), f"norm_{m}"].median() for c in CONDITIONS]
    ax.plot(range(4), vals, "o-", color=col, ms=3, lw=1, label=m.replace("_", " "))
ax.set_xticks(range(4), CONDITIONS)
ax.set_yscale("log")
ax.set_ylabel("median ||g|| on B1 trajectories")
ax.set_title("Field size by method")
ax.legend(fontsize=6, ncol=2)
fig.tight_layout()
fig.savefig(FIGS / "guidance_fields.png")
plt.close(fig)

# figure: confidence against location error
fig, ax = plt.subplots(figsize=(3.5, 2.6))
for cond, col in zip(CONDITIONS, ["#000000", "#0072B2", "#009E73", "#D55E00"]):
    d = Ccols[(Ccols.condition == cond) & (Ccols.stratum == "floor") & (Ccols.variant == "0.05D")]
    ax.plot(d.range_error.abs().clip(upper=5), d.p, ".", ms=1.5, alpha=0.3, color=col, label=cond)
ax.set_xlabel("abs. range error of column (m, clipped at 5)")
ax.set_ylabel("p of column")
ax.set_title("Floor-contact mirrors, decoupled 0.05")
ax.legend(fontsize=6, markerscale=4)
fig.tight_layout()
fig.savefig(FIGS / "confidence_vs_location.png")
plt.close(fig)


# examples
def trajs(cond, method, lam):
    return np.load(OUT / "runs" / cond / method.replace("@", "_pi") / f"lam{lam:g}_steps500" / "trajectories.npz")


ids_all = (LOGITS / "clean" / "val_ids.txt").read_text().split()
picks = []
s = sel[(sel.condition == "blur_2") & (sel.A == "M2D@0.05") & (sel.B == "B3D@0.05")].iloc[0]
cA, pA = per_scene("blur_2", "M2D@0.05", s.lam_A)
cB, pB = per_scene("blur_2", "B3D@0.05", s.lam_B)
d = (cA - cB)
picks.append(("blur_2", d.idxmin(), "probabilistic better", s.lam_A, s.lam_B))
picks.append(("blur_2", d.idxmax(), "binary better", s.lam_A, s.lam_B))
s4 = sel[(sel.condition == "blur_4") & (sel.A == "M2D@0.05") & (sel.B == "B3D@0.05")].iloc[0]
c4, _ = per_scene("blur_4", "M2D@0.05", s4.lam_A)
f4 = F[(F.condition == "blur_4") & (F["cells_M2_0.05D"] == 0) & (F.stratum != "free")].scene
miss = c4.reindex(f4).sort_values(ascending=False)
picks.append(("blur_4", miss.index[0], "detector misses the mirror", s4.lam_A, s4.lam_B))
fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0))
for j, (cond, sid, what, lamA, lamB) in enumerate(picks):
    r = meta[sid]
    img = np.asarray(Image.open(f"data/rgb/val/{sid}.png"), dtype=np.float32) / 255
    axes[0, j].imshow(corrupt(img, cond, seed=ids_all.index(sid)))
    axes[0, j].set_axis_off()
    axes[0, j].set_title(f"{what}\n{sid}, {cond}")
    ids = (LOGITS / cond / "val_ids.txt").read_text().split()
    l = np.asarray(np.load(LOGITS / cond / "val_logits.npy", mmap_mode="r")[ids.index(sid)], np.float32)
    cam = Camera.from_metadata(r["camera"])
    p, sup, _ = decoupled_map(l, cam, T, LO, HI, shifts[cond]["fallback_shift"])
    ax = axes[1, j]
    ax.imshow(np.ma.masked_where(~sup, p), origin="lower", extent=[-4, 4, -4, 4], cmap="Blues", vmin=0, vmax=1)
    a, b = np.array(r["mirror"]["floor_segment"])
    ax.plot([a[0], b[0]], [a[1], b[1]], color="k", lw=2.5, solid_capstyle="butt")
    for m, lam, col in [("B3D@0.05", lamB, "#D55E00"), ("M2D@0.05", lamA, "#009E73")]:
        tau = trajs(cond, m, lam)[f"{sid}/{m}"]
        cm = per_scene(cond, m, lam)[0][sid]
        for t in tau:
            ax.plot(t[:, 0], t[:, 1], color=col, lw=0.6, alpha=0.5)
        ax.plot([], [], color=col, label=f"{m.split('@')[0]}, lambda {lam:g}: {cm:.0%} collide")
    ax.set_xlim(-2.5, 2.5); ax.set_ylim(-2, 3)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    if what.startswith("detector misses"):
        ax.text(0.98, 0.02, "no supported columns: both runs are\nunguided, so the paths coincide", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=6, color="0.3")
        ax.legend(fontsize=6, loc="lower left", bbox_to_anchor=(0.0, 0.12))
    else:
        ax.legend(fontsize=6, loc="lower left")
axes[1, 0].set_ylabel("y (m)")
fig.tight_layout()
fig.savefig(FIGS / "examples.png")
plt.close(fig)
lines += ["", "Examples (figures/examples.png): " + "; ".join(f"{w}: {s} ({c})" for c, s, w, _, _ in picks)]
(OUT / "mechanisms.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

"""Results figures for the README and docs/RESULTS.md, drawn from the stored confirmatory records.

Interval sources (also printed into figure_provenance.json):
  * paired contrasts (confirm_contrasts.png): copied from the frozen confirmatory analysis
    (results/confirm/analysis/analysis.json, whole-scene bootstrap, 10,000 resamples, seed 20270101);
  * method-level and stratum-level rates, and extra path relative to B1 (confirm_methods.png, safety_efficiency.png,
    strata.png): not in the frozen analysis, so computed here with a whole-scene percentile bootstrap
    (10,000 resamples, seed 0), descriptive only.
Point estimates come from the full-precision per-scene records and are checked against the frozen analysis.
Scene examples are chosen by fixed rules (below), identical to those of experiments/confirm_trajectories.py and
experiments/confirm_trajectory_gallery.py, so the same scenes are shown.

    python -m experiments.visualization.results_figures --data-root /path/to/private/AI360 --out docs/figures
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from experiments.visualization.common import (COLOR, DARK, GREY_TEXT, LONG, MARKER, METHODS, SHORT, PROB_CMAP, Data,
                                              args, bootstrap_mean_ci, draw_floor_map, draw_paths, draw_start_goal,
                                              draw_true_mirror, floor_axes, save, style)
from geometry.projection.camera import Camera
from geometry.projection.floor_projection import support_level, supported_map

GUIDED = METHODS[1:]
SHOWN = ["B1", "B3A@0.5", "M2A@0.5"]


def text_color(m):
    return DARK.get(m, COLOR[m])


# ------------------------------------------------------------------ checks against the frozen analysis
def check_against_frozen(data, C, L, floor):
    an = data.analysis()
    me = an["descriptives"]["methods_eligible"]
    rows = {}
    for m in METHODS:
        rows[m] = {"collision_here": float(C[m].mean()), "collision_frozen": me[m]["collision_rate"],
                   "path_here": float(L[m].mean()), "path_frozen": me[m]["path_mean_m"]}
        assert abs(rows[m]["collision_here"] - rows[m]["collision_frozen"]) < 1e-12, m
        assert abs(rows[m]["path_here"] - rows[m]["path_frozen"]) < 1e-9, m
    for s, mask in (("floor", floor), ("raised", ~floor)):
        fr = an["descriptives"]["by_stratum"][s]
        assert fr["n"] == int(mask.sum())
        for m in METHODS:
            assert abs(C[m][mask].mean() - fr["methods"][m]["collision_rate"]) < 1e-12, (s, m)
    return rows


# ------------------------------------------------------------------ C. methods
def fig_methods(C, L):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.38})
    stats = {}
    for i, m in enumerate(METHODS):
        e, lo, hi = bootstrap_mean_ci(C[m])
        axes[0].errorbar(i, 100 * e, yerr=[[100 * (e - lo)], [100 * (hi - e)]], fmt=MARKER[m], color=COLOR[m],
                         ms=5.5, capsize=2.5, lw=1.2, mec="black" if m != "B1" else COLOR[m], mew=0.4)
        axes[0].text(i, 100 * hi + 1.3, f"{100 * e:.1f}%", ha="center", va="bottom", fontsize=7, color="black")
        stats[m] = {"collision": [e, lo, hi]}
        if m != "B1":
            e2, lo2, hi2 = bootstrap_mean_ci(L[m] - L["B1"])
            axes[1].errorbar(i - 1, 100 * e2, yerr=[[100 * (e2 - lo2)], [100 * (hi2 - e2)]], fmt=MARKER[m],
                             color=COLOR[m], ms=5.5, capsize=2.5, lw=1.2, mec="black", mew=0.4)
            axes[1].text(i - 1, 100 * hi2 + 0.8, f"{100 * e2:.1f}", ha="center", va="bottom", fontsize=7)
            stats[m]["extra_path_cm"] = [100 * e2, 100 * lo2, 100 * hi2]
    axes[0].set_xticks(range(5), ["B1\nnone", "B3A\nbinary", "M2A\nprob.", "B3D\nbinary", "M2D\nprob."])
    axes[0].set_ylim(0, 38)
    axes[0].set_ylabel("collision rate (% of paths)")
    axes[0].set_title("Guidance lowers collisions from 32.7% to 10.6-13.4%")
    axes[1].set_xticks(range(4), ["B3A", "M2A", "B3D", "M2D"])
    axes[1].set_ylim(0, 29)
    axes[1].set_xlim(-0.5, 3.5)
    axes[1].set_ylabel("extra path length vs B1 (cm)")
    axes[1].set_title("Every guided method takes longer paths")
    axes[0].set_xlim(-0.6, 4.5)
    return fig, stats


# ------------------------------------------------------------------ D. paired contrasts (frozen intervals)
def fig_contrasts(data):
    an = data.analysis()
    oc = an["descriptives"]["other_contrasts"]
    coll = [("A  M2A − B3A", an["H1"]["describe_C"], "M2A@0.5", True, "≈ 1.9 × 10⁻¹⁰"),
            ("H2  M2D − B3D", an["H2"]["describe_C"], "M2D@0.05", True, "≈ 2.7 × 10⁻²⁷"),
            ("H3  interaction", an["H3"]["describe_I"], "B1", True, "≈ 5.0 × 10⁻¹⁰"),
            ("M2D − M2A", oc["M2D_vs_M2A"]["collision_complete_case"], "M2D@0.05", False, ""),
            ("B3D − B3A", oc["B3D_vs_B3A"]["collision_complete_case"], "B3D@0.05", False, "")]
    path = [("B  M2A − B3A, clipped ±5 m", an["H1"]["describe_E_clipped"], "M2A@0.5", True, "≈ 2.5 × 10⁻⁸"),
            ("M2D − B3D, clipped ±5 m", an["H2"]["describe_E_clipped"], "M2D@0.05", False, "")]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 3.9), gridspec_kw={"height_ratios": [5, 2.3], "hspace": 0.75})
    fig.subplots_adjust(left=0.25, right=0.58, top=0.84)
    used = {}
    for ax, rows, unit, xl in [(axes[0], coll, "pp", (-4.2, 3.2)), (axes[1], path, "cm", (-4.9, 1.0))]:
        for k, (lab, d, m, conf, p) in enumerate(rows):
            y = len(rows) - 1 - k
            e, (lo, hi) = 100 * d["mean"], [100 * v for v in d["ci95_bootstrap_whole_scene"]]
            col = "#3A3A3A" if m == "B1" else COLOR[m]
            ax.plot([lo, hi], [y, y], color=col, lw=2.2, solid_capstyle="butt")
            ax.plot(e, y, "o", color=col if conf else "white", mec=col, mew=1.4, ms=6, zorder=3)
            fmt = f"{e:+.3f}" if lab.startswith("A ") else f"{e:+.2f}"     # A: the canonical −0.995 pp
            ax.text(1.02, y, f"{fmt.replace('-', '−')} {unit}  [{lo:+.2f}, {hi:+.2f}]".replace("-", "−"),
                    transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=7)
            if p:
                ax.text(1.68, y, f"p {p}", transform=ax.get_yaxis_transform(), va="center", ha="left",
                        fontsize=7, color=GREY_TEXT)
            used[lab] = {"mean": d["mean"], "ci95_bootstrap_whole_scene": d["ci95_bootstrap_whole_scene"],
                         "source": "frozen analysis", "quantity": d["quantity"]}
        ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
        ax.axvline(0, color="0.55", lw=0.8, zorder=0)
        ax.set_xlim(*xl)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_xlabel("collision-rate difference (pp; < 0: fewer collisions)")
    axes[1].set_xlabel("path-length difference (cm; < 0: shorter)")
    fig.text(0.01, 0.99, "Paired per-scene contrasts, 4,000 scenes (filled: pre-specified hypothesis; open: "
             "descriptive)", fontsize=8, ha="left", va="top")
    axes[0].text(1.02, len(coll) - 0.45, "estimate  [95% CI]", transform=axes[0].get_yaxis_transform(),
                 fontsize=7, color=GREY_TEXT, va="bottom")
    axes[0].text(1.68, len(coll) - 0.45, "valid p (e-test)", transform=axes[0].get_yaxis_transform(),
                 fontsize=7, color=GREY_TEXT, va="bottom")
    return fig, used


# ------------------------------------------------------------------ B. safety vs efficiency
def fig_safety(C, L):
    fig, ax = plt.subplots(figsize=(4.4, 3.3))
    stats = {}
    offs = {"B3A@0.5": (0.35, 0.35), "M2A@0.5": (-0.35, 0.45), "B3D@0.05": (0.35, 0.3), "M2D@0.05": (-0.35, -0.5)}
    for m in GUIDED:
        ec, lc, hc = bootstrap_mean_ci(C[m])
        el, ll, hl = bootstrap_mean_ci(L[m] - L["B1"])
        ax.errorbar(100 * el, 100 * ec, xerr=[[100 * (el - ll)], [100 * (hl - el)]],
                    yerr=[[100 * (ec - lc)], [100 * (hc - ec)]], fmt=MARKER[m], color=COLOR[m], ms=6.5,
                    capsize=2, lw=1.1, mec="black", mew=0.5, zorder=3)
        dx, dy = offs[m]
        ax.text(100 * el + dx, 100 * ec + dy, SHORT[m], color=text_color(m), fontsize=8,
                ha="left" if dx > 0 else "right", va="center", fontweight="bold")
        stats[m] = {"collision": [ec, lc, hc], "extra_path_cm": [100 * el, 100 * ll, 100 * hl]}
    ax.set_xlim(17.5, 27)
    ax.set_ylim(9, 15.2)
    ax.set_xlabel("extra path length vs unguided B1 (cm)")
    ax.set_ylabel("collision rate (% of paths)")
    ax.set_title("Collisions against path cost, λ = 1 only")
    ax.text(17.65, 15.1, "↙ lower-left: fewer collisions,\n    shorter paths", fontsize=7, color=GREY_TEXT, va="top",
            ha="left")
    ax.text(26.9, 15.1, "unguided B1: 32.7%,\n0 cm (off this scale)", fontsize=7, color=GREY_TEXT, ha="right",
            va="top")
    return fig, stats


# ------------------------------------------------------------------ E. strata
def fig_strata(C, floor):
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    stats = {}
    for j, (mask, name) in enumerate([(floor, "floor"), (~floor, "raised")]):
        for i, m in enumerate(METHODS):
            e, lo, hi = bootstrap_mean_ci(C[m][mask], seed=1 + j)
            x = i + (j - 0.5) * 0.32
            ax.errorbar(x, 100 * e, yerr=[[100 * (e - lo)], [100 * (hi - e)]], fmt="o" if j == 0 else "s",
                        color=COLOR[m], mfc=COLOR[m] if j == 0 else "white", mec=COLOR[m] if m == "B1" else
                        ("black" if j == 0 else COLOR[m]), mew=0.5 if j == 0 else 1.3, ms=5.5, capsize=2, lw=1.1)
            stats[f"{name}/{m}"] = [e, lo, hi]
    ax.set_xticks(range(5), ["B1\nnone", "B3A\nbinary", "M2A\nprob.", "B3D\nbinary", "M2D\nprob."])
    ax.set_ylim(0, 38)
    ax.set_ylabel("collision rate (% of paths)")
    n_f, n_r = int(floor.sum()), int((~floor).sum())
    ax.legend(handles=[Line2D([], [], marker="o", color="0.35", lw=0, ms=5.5, label=f"mirror touches floor (n = {n_f:,})"),
                       Line2D([], [], marker="s", color="0.35", mfc="white", mew=1.3, lw=0, ms=5.5,
                              label=f"raised mirror (n = {n_r:,})")],
              loc="upper right", fontsize=7)
    ax.set_title("Raised mirrors break the floor-contact assumption (descriptive)")
    return fig, stats


# ------------------------------------------------------------------ A, F. scene examples
HIT_TEXT = {"B1": "#6B6B6B", "B3A@0.5": DARK["B3A@0.5"], "M2A@0.5": COLOR["M2A@0.5"]}


def scene_pair(data, ax_img, ax_floor, pos, title, ylabels=True):
    """Detector input with the predicted outline (top) and floor view with map, true mirror and stored paths."""
    sid = data.scenes[pos]
    meta, raw = data.meta[sid], data.logits(sid)
    ax_img.imshow(data.noisy(sid))
    ax_img.contour(raw, levels=[0.0], colors="#FFD84D", linewidths=0.9)
    ax_img.set_xticks([]), ax_img.set_yticks([])
    for sp in ax_img.spines.values():
        sp.set_visible(False)
    bz = meta["mirror"]["bottom_z"]
    where = "on floor" if bz == 0 else f"raised {bz * 100:.0f} cm"
    ax_img.set_title((title + "\n" if title else "") + f"{sid}  ·  {where}", fontsize=7, loc="left", pad=3,
                     linespacing=1.2)
    cam = Camera.from_metadata(meta["camera"])
    p, sup = supported_map(raw, cam, data.T, support_level(data.T, 0.5), hard=False)
    floor_axes(ax_floor)
    draw_floor_map(ax_floor, p, sup, binary=False, alpha=0.75)
    rec = data.record(pos)
    draw_paths(ax_floor, rec["B1/tau"], "B1", lw=0.6, alpha=0.55, zorder=2)
    draw_paths(ax_floor, rec["B3A@0.5/tau"], "B3A@0.5", lw=1.5, alpha=1.0, zorder=3)
    draw_paths(ax_floor, rec["M2A@0.5/tau"], "M2A@0.5", lw=0.6, alpha=1.0, zorder=4)
    draw_true_mirror(ax_floor, meta, lw=2.2)
    draw_start_goal(ax_floor, ms=3.8)
    hits = {m: int(rec[f"{m}/collided"].sum()) for m in SHOWN}
    for k, m in enumerate(SHOWN):
        ax_floor.text([0.0, 0.31, 0.65][k], 1.025, f"{SHORT[m]} {hits[m]}/16", transform=ax_floor.transAxes, fontsize=6.3,
                      color=HIT_TEXT[m], ha="left", va="bottom", fontweight="bold")
    ax_floor.tick_params(labelsize=6)
    if not ylabels:
        ax_floor.set_yticklabels([])
    return hits


def legend_handles():
    import matplotlib.patches as mpatches
    return [Line2D([], [], color=COLOR[m], lw=1.6, label=LONG[m]) for m in SHOWN] + [
        Line2D([], [], color="black", lw=2.2, label="true mirror base (ground truth)"),
        mpatches.Patch(color="#807DBA", label="floor map from detector"),
        Line2D([], [], color="#FFD84D", lw=1.2, label="predicted outline, p = 0.5")]


def scene_grid(data, items, title_lines, header=None, ncols=4, width=7.2):
    """items: [(title, position)]. Manual layout in inches so images and floor panels line up without gaps."""
    left, right, gap = 0.30, 0.05, 0.09
    cw = (width - left - right - (ncols - 1) * gap) / ncols
    fh = cw * 5.3 / 5.2
    t_h, hit_h, tick_h = 0.16 + 0.13 * title_lines, 0.19, 0.27
    block = t_h + cw + hit_h + fh + tick_h
    nrow = (len(items) + ncols - 1) // ncols
    head_h, leg_h = (0.30 if header else 0.05), 0.55
    H = head_h + nrow * block + leg_h
    fig = plt.figure(figsize=(width, H))
    out = []
    for i, (title, pos) in enumerate(items):
        r, c = divmod(i, ncols)
        x = left + c * (cw + gap)
        top = H - head_h - r * block
        ai = fig.add_axes([x / width, (top - t_h - cw) / H, cw / width, cw / H])
        af = fig.add_axes([x / width, (top - t_h - cw - hit_h - fh) / H, cw / width, fh / H])
        h = scene_pair(data, ai, af, int(pos), title, ylabels=(c == 0))
        out.append({"title": title, "scene": data.scenes[pos], "position": int(pos), "hits": h})
    if header:
        fig.text(0.005, 1 - 0.06 / H, header, fontsize=8.5, ha="left", va="top")
    fig.legend(handles=legend_handles(), loc="lower left", ncol=3, bbox_to_anchor=(0.0, 0.0), fontsize=7,
               handlelength=1.6, columnspacing=1.2)
    fig.text(0.995, 0.012, "floor axes in metres", fontsize=6.5, color=GREY_TEXT, ha="right", va="bottom")
    return fig, out


def trajectory_picks(data, hits, floor):
    pos = np.arange(len(floor))
    fl, ra = pos[floor], pos[~floor]
    b1, b3, m2 = hits["B1"], hits["B3A@0.5"], hits["M2A@0.5"]
    ok = fl[(b3[fl] == 0) & (m2[fl] == 0)]
    picks = [("Both guided methods succeed", int(ok[np.argmax(b1[ok])])),
             ("Probability guidance better", int(fl[np.argmax(b3[fl] - m2[fl])])),
             ("Binary guidance better", int(fl[np.argmax(m2[fl] - b3[fl])]))]
    bad = ra[b3[ra] + m2[ra] >= 28]
    moved = [np.abs(data.record(p)["M2A@0.5/tau"] - data.record(p)["B1/tau"]).max(axis=2).mean() for p in bad]
    picks.append(("Raised mirror: both fail", int(bad[int(np.argmax(moved))])))
    return picks


def gallery_picks(hits):
    rng = np.random.default_rng(2026)
    win = np.where((hits["B1"] >= 8) & (hits["M2A@0.5"] == 0))[0]
    succ = win[np.sort(rng.choice(len(win), 8, replace=False))]
    rand = np.sort(rng.choice(len(hits["B1"]), 8, replace=False))
    return succ, rand, len(win)


def main():
    a = args(__doc__.splitlines()[0])
    style(8)
    data = Data(a.data_root)
    C, L, hits, floor = data.per_scene()
    prov = {"checks_vs_frozen": check_against_frozen(data, C, L, floor)}
    f, prov["methods"] = fig_methods(C, L)
    save(f, a.out, "confirm_methods")
    f, prov["contrasts"] = fig_contrasts(data)
    save(f, a.out, "confirm_contrasts")
    f, prov["safety_efficiency"] = fig_safety(C, L)
    save(f, a.out, "safety_efficiency")
    f, prov["strata"] = fig_strata(C, floor)
    save(f, a.out, "strata")
    picks = trajectory_picks(data, hits, floor)
    f, prov["trajectories"] = scene_grid(data, picks, title_lines=2)
    f.savefig(a.out / "trajectory_examples.png", dpi=160)     # thumbnails near the renders' native 256 px
    plt.close(f)
    succ, rand, n_win = gallery_picks(hits)
    f, prov["gallery_random"] = scene_grid(data, [("", p) for p in rand], title_lines=1,
                                           header="Eight scenes drawn at random from the 4,000 (no condition on the outcome)")
    f.savefig(a.out / "confirm_gallery_random.png", dpi=145)
    plt.close(f)
    f, prov["gallery_successes"] = scene_grid(data, [("", p) for p in succ], title_lines=1,
                                              header=f"Selected successes: B1 hits in at least 8 of 16 paths and M2A in none "
                                              f"({n_win:,} of 4,000 scenes; 8 drawn at random)")
    f.savefig(a.out / "gallery_successes.png", dpi=145)
    plt.close(f)
    prov["n_success_scenes"] = int(n_win)
    (a.out / "figure_provenance.json").write_text(json.dumps(prov, indent=1, default=float))
    print(json.dumps({k: v for k, v in prov.items() if k in ("trajectories", "n_success_scenes")}, default=float))
    print([g["scene"] for g in prov["gallery_random"]])


if __name__ == "__main__":
    main()

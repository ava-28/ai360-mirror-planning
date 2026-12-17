"""Animation of the actual guided reverse-diffusion sampler on one real confirmatory scene.

Every displayed state comes from the sampler: `traced_sample` repeats, operation for operation, the loop of
planning/integration/guided_planner.sample (same random stream, same arithmetic) and only records the state after
each step. The scientific implementation is imported, not modified. The final states are checked twice:
  1. against planning.integration.guided_planner.sample itself, run here (must agree exactly);
  2. against the stored confirmatory records (agreement is limited by floating-point differences between machines,
     reported in animation_provenance.json).

Scene selection rule (disclosed in every caption): among floor-contact mirror scenes where both guided methods
(B3A, M2A) have no colliding path, the one where unguided planning (B1) collides most; ties go to the lowest
position. This shows the guidance mechanism; it is not a typical scene.

    python -m experiments.visualization.diffusion_animation --data-root /path/to/private/AI360 --out docs/media
"""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from experiments.confirm import core
from experiments.visualization.common import (COLOR, GREY_TEXT, LONG, Data, args, draw_floor_map, draw_start_goal,
                                              draw_true_mirror, floor_axes, style)
from geometry.projection.camera import Camera
from geometry.projection.floor_projection import support_level, supported_map
from planning.integration.guided_planner import sample
from trajectory_planner import guidance as seg_cost
from trajectory_planner import trajectory as tr
from trajectory_planner.diffusion import T_MIN, beta
from trajectory_planner.score import score, tweedie, tweedie_vjp

SHOWN = ["B1", "B3A@0.5", "M2A@0.5"]
LAM = 1.0


def traced_sample(prior, log_safety_grad, lam, n=16, n_steps=500, seed=0):
    """planning.integration.guided_planner.sample with the state recorded after every step.
    Returns (paths after each step, shape (n_steps + 1, n, H, 2); diffusion time of each recorded state)."""
    rng = np.random.default_rng(seed)
    dt = (1.0 - T_MIN) / n_steps
    x = rng.standard_normal((n, prior.means.shape[1]))
    states, times = [tr.from_interior(x)], [1.0]
    for i in range(n_steps):
        t = 1.0 - i * dt
        s = score(x, t, prior)
        if lam:
            tau_hat = tr.from_interior(tweedie(x, t, prior))
            g = tr.to_interior(log_safety_grad(tau_hat))
            s = s + lam * tweedie_vjp(x, t, prior, g)
        b = beta(t)
        x = x + (0.5 * b * x + b * s) * dt
        if i < n_steps - 1:
            x = x + np.sqrt(b * dt) * rng.standard_normal(x.shape)
        states.append(tr.from_interior(x))
        times.append(t - dt)
    return np.stack(states), np.array(times)


def select_scene(data):
    C, L, hits, floor = data.per_scene()
    ok = floor & (hits["B3A@0.5"] == 0) & (hits["M2A@0.5"] == 0)
    cand = np.where(ok)[0]
    return int(cand[np.argmax(hits["B1"][cand])])     # argmax returns the first (lowest position) on ties


def run_scene(data, pos):
    sid = data.scenes[pos]
    meta, raw = data.meta[sid], data.logits(sid)
    cam = Camera.from_metadata(meta["camera"])
    traces, finals, check = {}, {}, {}
    rec = data.record(pos)
    a, b = np.array(meta["mirror"]["floor_segment"])
    for m in SHOWN:
        grad, _ = core.guidance_for(m, raw, cam, data.T, data.shift)
        lam = LAM if grad else 0.0
        states, times = traced_sample(core.prior(), grad, lam, n=data.design["samples"],
                                      n_steps=data.design["steps"], seed=pos)
        ref = sample(core.prior(), grad, lam, n=data.design["samples"], n_steps=data.design["steps"], seed=pos)
        final = states[-1].astype(np.float32)
        stored = rec[f"{m}/tau"]
        clear = seg_cost.min_clearance(states[-1], a, b)
        collided = clear < seg_cost.ROBOT_RADIUS
        dev = np.abs(final - stored).max(axis=(1, 2))
        check[m] = {
            "identical_to_unmodified_sampler_here": bool(np.array_equal(states[-1], ref)),
            "max_abs_deviation_from_stored_m": float(dev.max()),
            "median_per_path_max_deviation_m": float(np.median(dev)),
            "collisions_reproduced": int(collided.sum()),
            "collisions_stored": int(rec[f"{m}/collided"].sum()),
            "same_collision_flags": bool(np.array_equal(collided, rec[f"{m}/collided"])),
            "mean_path_reproduced_m": float(tr.path_length(states[-1]).mean()),
            "mean_path_stored_m": float(rec[f"{m}/path_length"].mean()),
        }
        traces[m], finals[m] = states, collided
    p, sup = supported_map(raw, cam, data.T, support_level(data.T, 0.5), hard=False)
    return dict(sid=sid, pos=pos, meta=meta, traces=traces, times=times, collided=finals, p=p, sup=sup, check=check,
                progress=progress(traces))


def progress(traces):
    """Fraction of the way from the initial noise to the final paths: 1 - d_k / d_0, where d_k is the mean
    waypoint distance between recorded state k and the final state, averaged over methods (made monotone)."""
    d = sum(np.linalg.norm(s - s[-1], axis=-1).mean(axis=(1, 2)) for s in traces.values())
    return np.maximum.accumulate(1 - d / d[0])


def frame_indices(traces, n_move=95):
    """Recorded steps to display, equally spaced in progress, so frames go where the paths take shape rather than
    to the long, visually static high-noise phase. Every index is a real recorded state; nothing is interpolated."""
    pr = progress(traces)
    idx = np.unique(np.searchsorted(pr, np.linspace(0, pr[-1], n_move)).clip(0, len(pr) - 1))
    if idx[-1] != len(pr) - 1:
        idx = np.append(idx, len(pr) - 1)
    return idx


def closest_points(paths, a, b):
    """Point of each path closest to the mirror segment (for marking collisions in the final frame)."""
    out = []
    ab = b - a
    for t in paths:
        u = np.clip(((t - a) @ ab) / (ab @ ab), 0, 1)
        d = np.linalg.norm(t - (a + u[:, None] * ab), axis=1)
        out.append(t[np.argmin(d)])
    return np.array(out)


def draw_frame(fig, axes, run, k, final=False, steps=500):
    import matplotlib.patches as mpatches
    meta = run["meta"]
    a, b = np.array(meta["mirror"]["floor_segment"])
    for ax, m in zip(axes, SHOWN):
        ax.clear()
        floor_axes(ax, xlim=(-2.7, 2.7), ylim=(-2.2, 3.4), ticks=False)
        if m != "B1":
            draw_floor_map(ax, run["p"], run["sup"], binary=m.startswith("B3"), alpha=0.85)
        draw_true_mirror(ax, meta, lw=2.4)
        paths = run["traces"][m][k]
        f = run["progress"][k]
        for t in paths:
            ax.plot(t[:, 0], t[:, 1], color=COLOR[m], lw=0.45 + 0.65 * f, alpha=0.3 + 0.55 * f, zorder=3,
                    solid_capstyle="round")
        ax.plot([1.45, 2.45], [-2.0, -2.0], color="black", lw=1.2, zorder=9)
        ax.text(1.95, -1.93, "1 m", ha="center", va="bottom", fontsize=7)
        draw_start_goal(ax)
        if final:
            hit = run["collided"][m]
            if hit.any():
                cp = closest_points(paths[hit], a, b)
                ax.plot(cp[:, 0], cp[:, 1], "x", color="black", ms=4, mew=1.1, zorder=9)
            n_hit = int(hit.sum())
            ax.text(0.03, 0.03, f"{n_hit} of 16 paths hit the mirror", transform=ax.transAxes, fontsize=8.5,
                    color="black", ha="left", va="bottom", zorder=10,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.75", lw=0.6))
        sub = {"B1": "no guidance", "B3A@0.5": "binary map", "M2A@0.5": "probability map"}[m]
        ax.set_title(f"{LONG[m].split()[0]}  {sub}", fontsize=9, color="black", pad=4)
    t = run["times"][k]
    fig._step_text.set_text(f"step {k} of {steps}   ·   diffusion time t = {max(t, 0):.3f}")
    fig._bar.set_width(k / steps)


def build_figure(run):
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(8.0, 3.62), dpi=100)
    gs = fig.add_gridspec(1, 3, left=0.01, right=0.99, top=0.83, bottom=0.17, wspace=0.04)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    fig.text(0.01, 0.965, "The actual planner: 16 paths per method, denoised from identical noise",
             fontsize=10.5, ha="left", va="top")
    fig._step_text = fig.text(0.01, 0.905, "", fontsize=8.5, color=GREY_TEXT, ha="left", va="top")
    bar_ax = fig.add_axes([0.745, 0.895, 0.245, 0.018])
    bar_ax.set_xlim(0, 1), bar_ax.set_ylim(0, 1), bar_ax.axis("off")
    bar_ax.add_patch(mpatches.Rectangle((0, 0), 1, 1, fc="#E5E5E5", ec="none"))
    fig._bar = mpatches.Rectangle((0, 0), 0, 1, fc="#4C6FA5", ec="none")
    bar_ax.add_patch(fig._bar)
    fig.text(0.735, 0.904, "noise → paths", fontsize=7.4, va="center", ha="right", color=GREY_TEXT)
    handles = [Line2D([], [], color="black", lw=2.4, label="true mirror (evaluation only)"),
               mpatches.Patch(color="#6A51A3", alpha=0.85, label="detector floor map (guidance input)"),
               Line2D([], [], marker="x", color="black", lw=0, mew=1.3, label="collision"),
               Line2D([], [], marker="o", color="black", lw=0, ms=4, label="start"),
               Line2D([], [], marker="*", color="black", lw=0, ms=7, label="goal")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.005, 0.06), ncol=5, fontsize=7.4,
               handlelength=1.4, columnspacing=1.1)
    fig.text(0.01, 0.012, f"Real scene {run['sid']}, selected to show the mechanism (not typical). "
             "Collision rates over 4,000 scenes: B1 32.7%, B3A 11.9%, M2A 10.9%.",
             fontsize=7.4, color=GREY_TEXT, ha="left", va="bottom")
    return fig, axes


def render(run, out, fps=12, hold_start=0.8, hold_end=3.0, gif_width=720):
    import matplotlib.pyplot as plt
    idx = frame_indices(run["traces"])
    frames = [(int(idx[0]), False)] * int(hold_start * fps) + [(int(i), False) for i in idx] + \
             [(int(idx[-1]), True)] * int(hold_end * fps)
    fig, axes = build_figure(run)
    tmp = Path(tempfile.mkdtemp())
    last = None
    n = 0
    for k, fin in frames:
        key = (k, fin)
        if key != last:
            draw_frame(fig, axes, run, k, final=fin)
            fig.savefig(tmp / "cur.png", dpi=240, facecolor="white")      # 1920 px wide for the MP4
            last = key
        shutil.copy(tmp / "cur.png", tmp / f"f{n:04d}.png")
        n += 1
    # MP4 (H.264), and a GIF with one shared palette
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(tmp / "f%04d.png"),
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-preset", "slow", "-crf", "23",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / "diffusion_planner.mp4")], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(tmp / "f%04d.png"),
                    "-vf", f"scale={gif_width}:-1:flags=lanczos,palettegen=max_colors=64:stats_mode=full",
                    str(tmp / "pal.png")], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(tmp / "f%04d.png"),
                    "-i", str(tmp / "pal.png"), "-lavfi",
                    f"scale={gif_width}:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=none:diff_mode=rectangle",
                    "-loop", "0", str(out / "diffusion_planner.gif")], check=True)
    plt.close(fig)
    shutil.rmtree(tmp)
    return len(frames), len(idx)


def static_figure(run, out):
    """Fallback: four recorded states (rows) for each method (columns)."""
    import matplotlib.pyplot as plt
    times, pr = run["times"], run["progress"]
    picks = [0] + [int(np.searchsorted(pr, q * pr[-1])) for q in (0.5, 0.85)] + [len(times) - 1]
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.9))
    a, b = np.array(run["meta"]["mirror"]["floor_segment"])
    for r, m in enumerate(SHOWN):
        for c, k in enumerate(picks):
            ax = axes[r, c]
            floor_axes(ax, xlim=(-2.7, 2.7), ylim=(-2.2, 3.4), ticks=False)
            if m != "B1":
                draw_floor_map(ax, run["p"], run["sup"], binary=m.startswith("B3"), alpha=0.85)
            draw_true_mirror(ax, run["meta"], lw=2.0)
            f = pr[k]
            for t in run["traces"][m][k]:
                ax.plot(t[:, 0], t[:, 1], color=COLOR[m], lw=0.35 + 0.45 * f, alpha=0.3 + 0.55 * f, zorder=3)
            draw_start_goal(ax, ms=3.5)
            if c == 3:
                hit = run["collided"][m]
                if hit.any():
                    cp = closest_points(run["traces"][m][k][hit], a, b)
                    ax.plot(cp[:, 0], cp[:, 1], "x", color="black", ms=4, mew=1.1, zorder=9)
                ax.text(0.04, 0.04, f"{int(hit.sum())}/16 hit", transform=ax.transAxes, fontsize=7.5,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.75", lw=0.5))
            if r == 0:
                lab = "final paths (t ≈ 0)" if k == len(times) - 1 else f"step {k}, t = {times[k]:.2f}"
                ax.set_title(lab, fontsize=8)
            if c == 0:
                ax.set_ylabel(LONG[m], fontsize=8, color="black")
    fig.tight_layout(h_pad=0.4, w_pad=0.3)
    fig.savefig(out / "diffusion_planner_static.png", dpi=160)
    plt.close(fig)
    return picks


def main():
    a = args(__doc__.splitlines()[0])
    style()
    data = Data(a.data_root)
    pos = select_scene(data)
    run = run_scene(data, pos)
    n_frames, n_states = render(run, a.out)
    picks = static_figure(run, a.out)
    prov = {"scene": run["sid"], "position": pos, "selection_rule": __doc__.split("Scene selection rule")[1].split(
        "\n\n")[0].strip(), "methods": SHOWN, "steps": int(data.design["steps"]), "samples": int(data.design["samples"]),
        "frames": n_frames, "distinct_recorded_states_shown": n_states, "static_states": picks,
        "checks": run["check"]}
    (a.out / "animation_provenance.json").write_text(json.dumps(prov, indent=1))
    print(json.dumps(prov, indent=1))


if __name__ == "__main__":
    main()

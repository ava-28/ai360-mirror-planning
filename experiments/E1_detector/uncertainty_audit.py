# Perception-only uncertainty audit on VALIDATION images, with an existing checkpoint (no training).
#
#   python -m experiments.E1_detector.uncertainty_audit --conditions clean noise_0.02 ...   (inference + metrics)
#   python -m experiments.E1_detector.uncertainty_audit --report                            (tables + figures)
#   add --save-logits outputs/audit_seed0 to keep the logits (used by U1, so planning sees exactly these outputs)
#
# Conditions (fixed in advance):
#   clean
#   noise_s      additive Gaussian noise, std s on the [0, 1] pixel scale (seeded per image)
#   blur_r       Gaussian blur, radius r pixels
#   bright_f     pixel values times f
#   contrast_f   (x - image mean) * f + image mean
# Natural strata on the clean images, defined from ground truth / metadata only, never from
# the detector output: partial view (a mirror corner outside the image), small (lowest quartile
# of mirror pixel count on val), occluded bottom edge (mask bottom >= 3 px above the projected
# bottom edge in more than 30% of the columns where that edge is in view).
#
# Probabilities use the temperature fitted on clean validation data (T_fit). A temperature
# refitted on each condition is also reported as a diagnostic (it is fitted and evaluated on
# the same images, so it is an oracle, not a deployable method).

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from perception.corruptions import corrupt

ALL = ["clean", "noise_0.02", "noise_0.05", "noise_0.1", "blur_1", "blur_2", "blur_4",
       "bright_0.5", "bright_0.75", "bright_1.5", "contrast_0.3", "contrast_0.6", "contrast_1.5"]
BINS = np.linspace(0, 1, 41)

parser = argparse.ArgumentParser()
parser.add_argument("--conditions", nargs="+", default=ALL)
parser.add_argument("--checkpoint", default="checkpoints/segformer_seed0/best")
parser.add_argument("--run", default="outputs/seed0", help="saved clean logits, for a consistency check")
parser.add_argument("--data", default="data")
parser.add_argument("--split", default="val")
parser.add_argument("--e1-metrics", default="results/E1/e1_metrics.json")
parser.add_argument("--support", default="results/projection/support_selection_seed0.json")
parser.add_argument("--out", default="results/uncertainty_audit")
parser.add_argument("--report", action="store_true")
parser.add_argument("--save-logits", default=None,
                    help="also save each condition's logits to <dir>/<condition>/<split>_logits.npy (float16)")
args = parser.parse_args()

data, out = Path(args.data), Path(args.out)
(out / "conditions").mkdir(parents=True, exist_ok=True)
ids = (data / "splits" / f"{args.split}.txt").read_text().split()
meta = {}
with open(data / "metadata" / f"{args.split}.jsonl") as f:
    for line in f:
        r = json.loads(line)
        meta[r["scene_id"]] = r
T_fit = json.loads(Path(args.e1_metrics).read_text())[Path(args.run).name]["temperature"]
EXAMPLES = [s for s in ids if meta[s]["has_mirror"]][:3] + [s for s in ids if not meta[s]["has_mirror"]][:1]


def strata():
    from geometry.projection.camera import Camera
    masks = {s: np.array(Image.open(data / "masks" / args.split / f"{s}.png")) > 127 for s in ids}
    sizes = [masks[s].sum() for s in ids if meta[s]["has_mirror"]]
    small_cut = np.percentile(sizes, 25)
    groups = {"partial_view": [], "small": [], "occluded_bottom": [], "full_view": []}
    for s in ids:
        m = meta[s]["mirror"]
        if m is None:
            continue
        c = np.array(m["center"]) + 0.01 * np.array(m["normal"])
        w, h = m["half_width"] * np.array(m["x_axis"]), m["half_height"] * np.array(m["y_axis"])
        uv, _ = Camera.from_metadata(meta[s]["camera"]).project(np.array([c - w - h, c + w - h, c + w + h, c - w + h]))
        full = bool(((uv >= 0) & (uv <= 256)).all())
        groups["full_view" if full else "partial_view"].append(s)
        if masks[s].sum() <= small_cut:
            groups["small"].append(s)
        # bottom edge between the two lower corners, row as a function of column
        (u0, v0), (u1, v1) = uv[0], uv[1]
        cols = np.arange(int(np.ceil(min(u0, u1))), int(np.floor(max(u0, u1))))
        cols = cols[(cols >= 0) & (cols < 256)]
        if len(cols) >= 5 and abs(u1 - u0) > 1e-6:
            edge = v0 + (cols + 0.5 - u0) * (v1 - v0) / (u1 - u0)
            inside = (edge >= 0) & (edge < 256)
            mk = masks[s][:, cols[inside]]
            has = mk.any(axis=0)
            lowest = 255 - np.argmax(mk[::-1], axis=0)
            gap = edge[inside] - (lowest + 1)
            if inside.sum() >= 5 and np.mean(~has | (gap >= 3)) > 0.3:
                groups["occluded_bottom"].append(s)
    return groups, float(small_cut)


def metrics(logits, masks, sel=None):
    from calibration.metrics.calibration_metrics import brier, column_level, ece, nll, sigmoid
    from calibration.temperature_scaling.temperature import fit_temperature
    from perception.evaluation.seg_metrics import auroc, iou_per_image, iou_pooled, precision_recall
    if sel is not None:
        logits, masks = logits[sel], masks[sel]
    q = sigmoid(logits / T_fit)
    pred = logits > 0
    has = masks.any(axis=(1, 2))
    r = {"images": int(len(masks)), "mirror_images": int(has.sum())}
    if has.any():
        r["iou_mean"] = iou_per_image(pred, masks)
        r["iou_pooled"] = iou_pooled(pred, masks)
        r["precision"], r["recall"] = precision_recall(pred, masks)
        mq = q[masks]
        r["mirror_px_uncertain"] = float(((mq > 0.05) & (mq < 0.95)).mean())
        r["mirror_px_mean_q"] = float(mq.mean())
        col_q, col_y = column_level(q, masks)
        mc = col_q[col_y]
        r["mirror_col_uncertain"] = float(((mc > 0.05) & (mc < 0.95)).mean())
        r["hist_mirror_px"] = np.histogram(mq, BINS)[0].tolist()
        r["hist_mirror_col"] = np.histogram(mc, BINS)[0].tolist()
    bq = q[~masks]
    r["background_px_above_0.05"] = float((bq > 0.05).mean())
    r["hist_background_px"] = np.histogram(bq, BINS)[0].tolist()
    if has.any() and (~has).any():
        r["image_auroc"] = auroc(q.reshape(len(q), -1).max(1), has)
    r["pixel_nll"], r["pixel_brier"], r["pixel_ece"] = nll(q, masks), brier(q, masks), ece(q, masks)
    col_q, col_y = column_level(q, masks)
    r["column_nll"], r["column_ece"] = nll(col_q, col_y), ece(col_q, col_y)
    T_oracle = fit_temperature(logits, masks)
    q2 = sigmoid(logits / T_oracle)
    c2, y2 = column_level(q2, masks)
    r["T_refit_oracle"], r["pixel_ece_refit"], r["column_ece_refit"] = T_oracle, ece(q2, masks), ece(c2, y2)
    return r


def support_stats(logits, masks):
    from geometry.projection.floor_projection import support_level, supported_columns
    res = {}
    for pi_s in [0.5, 0.05]:
        level = support_level(T_fit, pi_s)
        rec, tot, phantom, n_free = 0, 0, 0, 0
        for l, m in zip(logits, masks):
            ok, _, _ = supported_columns(l, level)
            gt = m.any(axis=0)
            if gt.any():
                rec += int((ok & gt).sum())
                tot += int(gt.sum())
            else:
                n_free += 1
                phantom += bool(ok.any())
        res[str(pi_s)] = {"mirror_column_recall": rec / max(tot, 1), "phantom_image_rate": phantom / max(n_free, 1)}
    return res


def run_conditions():
    import torch
    from perception.dataset import MEAN, STD
    from perception.models.segformer import mirror_logit
    from transformers import SegformerForSemanticSegmentation
    torch.manual_seed(0)
    model = SegformerForSemanticSegmentation.from_pretrained(args.checkpoint).eval()
    masks = np.stack([np.array(Image.open(data / "masks" / args.split / f"{s}.png")) > 127 for s in ids])
    groups, small_cut = strata()
    saved_clean = np.load(Path(args.run) / f"{args.split}_logits.npy", mmap_mode="r")
    for cond in args.conditions:
        logits = np.zeros((len(ids), 256, 256), dtype=np.float32)
        examples = {}
        for start in range(0, len(ids), 32):
            batch = []
            for j, s in enumerate(ids[start:start + 32]):
                img = np.asarray(Image.open(data / "rgb" / args.split / f"{s}.png"), dtype=np.float32) / 255
                img = corrupt(img, cond, seed=start + j)
                batch.append(((img - MEAN) / STD).transpose(2, 0, 1))
                if s in EXAMPLES:
                    examples[s] = img
            with torch.no_grad():
                l = mirror_logit(model, torch.from_numpy(np.stack(batch).astype(np.float32)))
            logits[start:start + len(batch)] = l.numpy()
        if args.save_logits:
            d = Path(args.save_logits) / cond
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / f"{args.split}_logits.npy", logits.astype(np.float16))
            (d / f"{args.split}_ids.txt").write_text("\n".join(ids) + "\n")
        r = {"condition": cond, "T_fit": T_fit, "all": metrics(logits, masks), "support": support_stats(logits, masks)}
        if cond == "clean":
            r["check_vs_saved_logits_max_abs_diff"] = float(np.abs(logits - np.asarray(saved_clean, dtype=np.float32)).max())
            index = {s: i for i, s in enumerate(ids)}
            r["strata"] = {name: metrics(logits, masks, np.array([index[s] for s in group]))
                           for name, group in groups.items()}
            r["strata_sizes"] = {k: len(v) for k, v in groups.items()}
            r["small_pixel_cutoff"] = small_cut
        (out / "conditions" / f"{cond}.json").write_text(json.dumps(r))
        np.savez_compressed(out / "conditions" / f"{cond}_examples.npz",
                            **{s: logits[ids.index(s)].astype(np.float16) for s in EXAMPLES},
                            **{f"rgb_{s}": (examples[s] * 255).astype(np.uint8) for s in EXAMPLES})
        a = r["all"]
        print(f"{cond:13s} IoU {a['iou_mean']:.3f}  uncertain mirror px {a['mirror_px_uncertain']:.3f}  "
              f"pixel ECE {a['pixel_ece']:.4f}  column ECE {a['column_ece']:.4f}  T_refit {a['T_refit_oracle']:.2f}", flush=True)


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = {c: json.loads((out / "conditions" / f"{c}.json").read_text())
           for c in ALL if (out / "conditions" / f"{c}.json").exists()}
    keys = [("iou_mean", "IoU (mirror images)"), ("precision", "precision"), ("recall", "recall"),
            ("image_auroc", "image AUROC"), ("mirror_px_uncertain", "mirror px with 0.05<q<0.95"),
            ("mirror_col_uncertain", "mirror columns with 0.05<max q<0.95"),
            ("background_px_above_0.05", "background px with q>0.05"),
            ("pixel_ece", "pixel ECE @T_fit"), ("pixel_brier", "pixel Brier @T_fit"), ("pixel_nll", "pixel NLL @T_fit"),
            ("column_ece", "column ECE @T_fit"), ("T_refit_oracle", "T refit (oracle)"),
            ("column_ece_refit", "column ECE @T_refit")]
    lines = ["# Perception uncertainty audit (validation, detector seed 0, no retraining)", "",
             f"T_fit = {next(iter(res.values()))['T_fit']:.3f} (fitted on clean validation). "
             "All conditions are reported, including those where the detector fails.", ""]
    if "clean" in res and "check_vs_saved_logits_max_abs_diff" in res["clean"]:
        lines += [f"Consistency check: clean logits recomputed on CPU differ from the saved (MPS) logits by at most "
                  f"{res['clean']['check_vs_saved_logits_max_abs_diff']:.3f} in logit units.", ""]
    lines += ["## Image conditions", "", "| condition | " + " | ".join(k[1] for k in keys) +
              " | support recall (pi_s 0.5 / 0.05) | phantom images (0.5 / 0.05) |",
              "|---|" + "---|" * (len(keys) + 2)]
    for c, r in res.items():
        a, sp = r["all"], r["support"]
        lines.append(f"| {c} | " + " | ".join(f"{a.get(k, float('nan')):.4f}" for k, _ in keys) +
                     f" | {sp['0.5']['mirror_column_recall']:.3f} / {sp['0.05']['mirror_column_recall']:.3f}"
                     f" | {sp['0.5']['phantom_image_rate']:.3f} / {sp['0.05']['phantom_image_rate']:.3f} |")
    if "clean" in res and "strata" in res["clean"]:
        cl = res["clean"]
        lines += ["", f"## Natural strata (clean images; small = at most {cl['small_pixel_cutoff']:.0f} mirror pixels)", "",
                  "| stratum | mirror images | " + " | ".join(k[1] for k in keys[:6] + keys[7:8] + keys[10:11]) + " |",
                  "|---|---|" + "---|" * 8]
        for name, r in cl["strata"].items():
            lines.append(f"| {name} | {r['mirror_images']} | " +
                         " | ".join(f"{r.get(k, float('nan')):.4f}" for k, _ in keys[:6] + keys[7:8] + keys[10:11]) + " |")
    (out / "audit.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    families = {"noise": [0, 0.02, 0.05, 0.1], "blur": [0, 1, 2, 4], "bright": [1, 0.5, 0.75, 1.5],
                "contrast": [1, 0.3, 0.6, 1.5]}

    def cond_name(fam, v):
        return "clean" if (fam in ("noise", "blur") and v == 0) or (fam in ("bright", "contrast") and v == 1) else f"{fam}_{v:g}"

    # severity curves
    panels = [("iou_mean", "IoU"), ("mirror_px_uncertain", "uncertain mirror pixels"),
              ("pixel_ece", "pixel ECE @T_fit"), ("column_ece", "column ECE @T_fit")]
    fig, axes = plt.subplots(len(families), len(panels), figsize=(15, 11))
    for row, (fam, vals) in zip(axes, families.items()):
        vals = sorted(vals)
        for ax, (k, title) in zip(row, panels):
            pts = [(v, res[cond_name(fam, v)]["all"][k]) for v in vals if cond_name(fam, v) in res]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-")
            if k == "column_ece":
                pts2 = [(v, res[cond_name(fam, v)]["all"]["column_ece_refit"]) for v in vals if cond_name(fam, v) in res]
                ax.plot([p[0] for p in pts2], [p[1] for p in pts2], "s--", label="T refit (oracle)")
                ax.legend(fontsize=7)
            ax.set_xlabel(fam)
            ax.set_title(title, fontsize=9)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(figs / f"severity_curves.{ext}", dpi=130)
    plt.close(fig)

    # probability distributions on true mirror pixels and on background
    centers = 0.5 * (BINS[1:] + BINS[:-1])
    fig, axes = plt.subplots(2, len(families), figsize=(16, 7))
    for j, (fam, vals) in enumerate(families.items()):
        for v in sorted(vals):
            c = cond_name(fam, v)
            if c not in res:
                continue
            for i, key in enumerate(["hist_mirror_px", "hist_background_px"]):
                h = np.array(res[c]["all"][key], dtype=float)
                axes[i, j].step(centers, h / h.sum(), where="mid", label=c)
        for i, t in enumerate(["q on true mirror pixels", "q on background pixels"]):
            axes[i, j].set_yscale("log")
            axes[i, j].set_xlabel("predicted P(mirror) at T_fit")
            axes[i, j].set_title(f"{fam}: {t}", fontsize=9)
            axes[i, j].legend(fontsize=7)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(figs / f"probability_distributions.{ext}", dpi=130)
    plt.close(fig)

    # probability maps for the same scenes under the strongest level of each family
    show = [c for c in ["clean", "noise_0.1", "blur_4", "bright_0.5", "contrast_0.3", "bright_1.5"] if c in res]
    loaded = {c: np.load(out / "conditions" / f"{c}_examples.npz") for c in show}
    fig, axes = plt.subplots(len(show), 2 * len(EXAMPLES), figsize=(2.4 * 2 * len(EXAMPLES), 2.5 * len(show)))
    for i, c in enumerate(show):
        for j, s in enumerate(EXAMPLES):
            axes[i, 2 * j].imshow(loaded[c][f"rgb_{s}"])
            q = 1 / (1 + np.exp(-np.asarray(loaded[c][s], dtype=np.float32) / T_fit))
            axes[i, 2 * j + 1].imshow(q, cmap="magma", vmin=0, vmax=1)
            axes[i, 2 * j].set_title(f"{c}\n{s}", fontsize=7)
            axes[i, 2 * j + 1].set_title("P(mirror) @T_fit", fontsize=7)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(figs / f"probability_maps.{ext}", dpi=110)
    plt.close(fig)
    print("figures in", figs)


if args.report:
    report()
else:
    run_conditions()

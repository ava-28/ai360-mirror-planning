# One HTML page with every result so far (tables from the results/*.md files, figures embedded),
# in the style of results/E1/report.html.
#   python -m experiments.make_status_report          -> results/report.html
# It only reads results; nothing is recomputed here. Re-run analyze_u1 first for the latest U1 numbers.
import base64
import html
import json
import re
import time
from pathlib import Path

R = Path("results")


def inline(text):
    text = html.escape(text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    return text


def md_to_html(md, shift=1):
    # headings, pipe tables, bullet and numbered lists, paragraphs; '# ' becomes h(1 + shift)
    out, table, items, kind = [], [], [], None

    def flush():
        nonlocal kind
        if table:
            rows = [r.strip().strip("|").split("|") for r in table if not re.fullmatch(r"[\s|:-]+", r)]
            head, body = rows[0], rows[1:]
            out.append("<table><tr>" + "".join(f"<th>{inline(c.strip())}</th>" for c in head) + "</tr>"
                       + "".join("<tr>" + "".join(f"<td>{inline(c.strip())}</td>" for c in r) + "</tr>" for r in body)
                       + "</table>")
            table.clear()
        if items:
            out.append(f"<{kind}>" + "".join(f"<li>{inline(i)}</li>" for i in items) + f"</{kind}>")
            items.clear()
            kind = None

    for line in md.replace("\\|", "/").splitlines():
        s = line.strip()
        if s.startswith("|"):
            table.append(s)
            continue
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)", line)
        if m and not s.startswith("#"):
            k = "ol" if m.group(2)[0].isdigit() else "ul"
            if items and (k != kind or table):
                flush()
            if len(m.group(1)) >= 2 and items:
                items[-1] += " / " + m.group(3)       # nested item: keep it with its parent
            else:
                kind = k
                items.append(m.group(3))
            continue
        flush()
        h = re.match(r"^(#+)\s+(.*)", s)
        if h:
            level = min(len(h.group(1)) + shift, 6)
            out.append(f"<h{level}>{inline(h.group(2))}</h{level}>")
        elif s:
            out.append(f"<p>{inline(s)}</p>")
    flush()
    return "\n".join(out)


def figure(path, caption=""):
    p = Path(path)
    if not p.exists():
        return ""
    b64 = base64.b64encode(p.read_bytes()).decode()
    cap = f"<figcaption>{html.escape(caption)}</figcaption>" if caption else ""
    return f"<figure><img src='data:image/png;base64,{b64}'>{cap}</figure>"


def md_file(path, shift=2, collapsed=False, label="full tables"):
    p = Path(path)
    if not p.exists():
        return f"<p class='missing'>{html.escape(str(p))} not found</p>"
    body = md_to_html(p.read_text(), shift)
    if collapsed:
        return f"<details><summary>{html.escape(label)} ({html.escape(str(p))})</summary>{body}</details>"
    return body + f"<p class='src'>source: {html.escape(str(p))}</p>"


# U1 progress, read from the run log and the latest analysis
log = (R / "U1" / "run.log").read_text() if (R / "U1" / "run.log").exists() else ""
n_ok = len(re.findall(r"\s ok \s", log))
done = "all done" in log
u1 = json.loads((R / "U1" / "u1_results.json").read_text()) if (R / "U1" / "u1_results.json").exists() else {}
prim = {p["id"]: p for p in u1.get("primary", [])}


def prim_line(pid):
    p = prim.get(pid)
    if not p or p.get("status") != "ok":
        return f"{pid}: not available yet"
    return (f"{pid} ({p['hypothesis']}, {p['condition']}, {p['A']} vs {p['B']}): "
            f"{100 * p['estimate']:+.1f} pp [{100 * p['lo']:+.1f}, {100 * p['hi']:+.1f}], Holm p = {p['p_holm']:.3f}")


parts = ["<!DOCTYPE html><html><head><meta charset='utf-8'><title>AI 360: results so far</title><style>",
         "body{font-family:-apple-system,Helvetica,sans-serif;max-width:1150px;margin:2em auto;padding:0 1em;color:#222;line-height:1.45}",
         "table{border-collapse:collapse;margin:.5em 0 1.5em;font-size:.85em}",
         "th,td{border:1px solid #ccc;padding:4px 8px;text-align:right}th{background:#f2f2f2}",
         "td:first-child,th:first-child{text-align:left}img{max-width:100%;border:1px solid #ddd}",
         "figure{margin:.5em 0 1.5em}figcaption{font-size:.85em;color:#555}",
         "details{margin:.5em 0 1.5em}summary{cursor:pointer;color:#0b5394}",
         ".src,.missing{font-size:.8em;color:#777}.note{background:#fff8e1;border-left:4px solid #f0b400;padding:.6em 1em}",
         "nav a{margin-right:1em}h2{border-bottom:1px solid #ddd;padding-bottom:.2em;margin-top:2em}",
         "</style></head><body>",
         "<h1>AI 360: Diffusion path planning around mirrors with calibrated perception</h1>",
         f"<p>Results so far, generated {time.strftime('%Y-%m-%d %H:%M')} by experiments/make_status_report.py.</p>",
         "<nav><a href='#overview'>Overview</a><a href='#e1'>E1 detector</a><a href='#audit'>Uncertainty audit</a>"
         "<a href='#planner'>Planner checks</a><a href='#e2'>E2 to E5 planning</a><a href='#proj'>Corrected projection</a>"
         "<a href='#pilot'>U1 pilot</a><a href='#geom'>U1 geometry</a><a href='#u1'>Full U1</a>"
         "<a href='#why'>Why it helps</a><a href='#ablation'>Causal ablation</a><a href='#cost'>Computational cost</a>"
         "<a href='#bench'>Benchmark</a><a href='#frozen'>Held-out freeze</a></nav>"]

parts += ["<h2 id='overview'>Overview</h2>",
          f"<p class='note'><b>Full U1 status:</b> {n_ok} of 194 runs finished" + (" (complete)." if done else
          ", still running. U1 numbers below are interim: the Holm correction needs all four primary tests, and "
          "conditions that are not finished are incomplete.") + "</p>",
          "<ul>",
          "<li>Detector (E1): fine-tuned SegFormer-B0, see the E1 table for IoU, calibration and the zero-shot comparison.</li>",
          "<li>Original planning comparison (E2, original projection rule): any detector guidance cuts collisions "
          "strongly against no perception, but probability weighting (M2) does not separate from a binary mask (B3).</li>",
          "<li>Uncertainty audit: brightness and contrast do not matter; noise and blur do, and at blur 4 the detector "
          "mostly misses mirrors. Under blur the main failure is localization and missed detection; the detector also becomes overconfident.</li>",
          "<li>Corrected projection: geometry no longer depends on the temperature; the original rule is kept for reproducibility.</li>",
          "<li>Full U1 primary tests (collision difference at matched path length, negative favors the first method):<ul>"
          + "".join(f"<li>{html.escape(prim_line(k))}</li>" for k in ["P1", "P2", "P3", "P4"]) + "</ul></li>",
          "<li><a href='#why'>Why it helps</a> (exploratory): probability weighting mutes cells the detector is unsure about, "
          "which otherwise push the planner to the wrong side of the mirror about as often as the right one.</li>",
          "<li><a href='#ablation'>Causal ablation</a> (exploratory): muting only the unsure cells gives about two thirds of the "
          "gain; muting all cells equally gives none. Three scenes carry most of it.</li>",
          "<li><a href='#bench'>Benchmark</a>: equal time and memory on the same cells.</li>",
          "<li><a href='#cost'>Computational cost</a> (from U1 logs): on the same cells, probability weighting takes the same time as binary "
          "weighting, within about 2%.</li>",
          "</ul>",
          "<p>All U1 results are validation results. The log-survival term is a surrogate guidance cost, not a "
          "collision probability.</p>"]

parts += ["<h2 id='e1'>E1: mirror detector quality and calibration</h2>", md_file(R / "E1" / "e1_table.md"),
          figure(R / "E1" / "figures" / "training_curves.png", "Training and validation curves"),
          figure(R / "E1" / "figures" / "reliability_test.png", "Reliability diagrams (test)"),
          figure(R / "E1" / "figures" / "qualitative_test.png", "Examples (test): RGB, ground truth, P(mirror)")]

parts += ["<h2 id='audit'>Perception uncertainty audit (validation)</h2>",
          md_file(R / "uncertainty_audit" / "audit.md"),
          figure(R / "uncertainty_audit" / "figures" / "severity_curves.png", "Metrics against corruption severity"),
          figure(R / "uncertainty_audit" / "figures" / "probability_maps.png", "Inputs and probability maps under corruptions"),
          figure(R / "uncertainty_audit" / "figures" / "probability_distributions.png", "Distribution of mirror probabilities")]

parts += ["<h2 id='planner'>Diffusion planner checks</h2>",
          md_file(R / "tables" / "trajectory_planner_validation.md"),
          figure(R / "figures" / "trajectory_planner" / "01_prior_templates.png", "Prior route templates"),
          figure(R / "figures" / "trajectory_planner" / "02_unguided_recovery.png", "Unguided sampling recovers the prior"),
          figure(R / "figures" / "trajectory_planner" / "03_guided_samples.png", "Guided samples"),
          figure(R / "figures" / "trajectory_planner" / "04_guidance_sweep.png", "Guidance sweep")]

parts += ["<h2 id='e2'>E2 to E5: planning with the original projection</h2>",
          md_file(R / "planning_summary.md"),
          "<h3>Paired statistics (unadjusted for multiple comparisons)</h3>",
          md_file(R / "tables" / "paired_E2.md", shift=3), md_file(R / "tables" / "paired_sweeps.md", shift=3, collapsed=True,
                                                                 label="paired sweep tables"),
          figure(R / "figures" / "planning" / "E3_guidance_scale.png", "E3: guidance scale"),
          figure(R / "figures" / "planning" / "E4_temperature.png", "E4: temperature"),
          figure(R / "figures" / "planning" / "E5_steps.png", "E5: sampler steps")]

parts += ["<h2 id='proj'>Corrected projection</h2>",
          md_file(R / "projection" / "support_selection_seed0.md"),
          figure(R / "projection" / "projection_vs_temperature.png", "Original rule vs corrected support across temperatures")]

parts += ["<h2 id='pilot'>U1 pilot (24 scenes, exploratory)</h2>",
          figure(R / "U1_pilot" / "figures" / "pareto.png", "Pilot Pareto fronts"),
          figure(R / "U1_pilot" / "figures" / "effect_vs_uncertainty.png", "Pilot: effect against detector uncertainty"),
          figure(R / "U1_pilot" / "figures" / "scene_val_010031.png", "Pilot scene: identical logits and seeds for every method"),
          figure(R / "U1_pilot" / "figures" / "scene_val_010005.png", ""),
          figure(R / "U1_pilot" / "figures" / "scene_val_010004.png", ""),
          md_file(R / "U1_pilot" / "summary.md", collapsed=True, label="pilot tables")]

parts += ["<h2 id='geom'>U1 decoupled-support geometry check</h2>",
          md_file(R / "U1" / "geometry" / "geometry_check.md"),
          figure(R / "U1" / "geometry" / "decoupled_geometry.png",
                 "Where columns land at the 0.5 level, at 0.05 coupled and at 0.05 decoupled (three extreme scenes)")]

parts += ["<h2 id='u1'>Full U1 (validation, 200 scenes)" + ("" if done else ": interim") + "</h2>",
          figure(R / "U1" / "figures" / "pareto_fronts.png", "Collision rate against path excess; fronts per method"),
          figure(R / "U1" / "figures" / "paired_differences.png", "Paired collision differences at matched path excess 0.25 m"),
          figure(R / "U1" / "figures" / "fronts_by_stratum.png", "Fronts for floor-contact and raised mirrors"),
          figure(R / "U1" / "figures" / "steps_500_vs_1000.png", "500 vs 1000 sampler steps (blur 2)"),
          md_file(R / "U1" / "summary.md")]
if (R / "U1" / "mechanisms.md").exists():
    parts += [md_file(R / "U1" / "mechanisms.md")]

parts += ["<h2 id='why'>Why probability weighting helps (exploratory)</h2>",
          figure(R / "U1" / "figures" / "mechanism.png",
                 "Left: how much of a cell's binary push remains under probability weighting. Middle: what the detector's confidence "
                 "in an image column really means. Right: where the binary sideways push points, by confidence, and how much of it "
                 "probability weighting keeps (noise, scenes where one side is clearly safer)."),
          figure(R / "U1" / "figures" / "scenes_five.png",
                 "The five influential scenes, lambda = 1. White outline: true mirror in the image. Black line: true mirror on the floor. "
                 "Darker blue: stronger obstacle cost. Dots: start and goal. Last column: sideways push before the route is chosen, orange binary, green probabilistic."),
          figure(R / "U1" / "figures" / "scenes_binary_better.png", "Scenes where binary weights do better, same layout."),
          figure(R / "U1" / "figures" / "sensitivity.png", "Effect with and without the most influential scenes (95% intervals)."),
          "<p class='note'>The <a href='#ablation'>causal ablation</a> below followed up on this section. It confirms that muting "
          "unsure cells matters, and corrects two points: path stretching looks like a symptom, not the cause, and the sideways "
          "push does not explain every scene.</p>",
          md_file(R / "U1" / "explain.md", shift=0)]
A = R / "U1_ablation"
parts += ["<h2 id='ablation'>Causal ablation (exploratory)</h2>",
          figure(A / "figures" / "ablation.png", "154 noise scenes. Left: each curve is one arm at lambda 0.5, 1 and 2. Right: negative favors the first arm."),
          figure(A / "figures" / "ten_scenes.png", "Collision rate (%) in the ten selected scenes, lambda 1. Top: influential scenes. Bottom: scenes where binary wins."),
          md_file(A / "ablation.md", shift=0)]
parts += ["<h2 id='cost'>Computational cost</h2>",
          figure(R / "U1" / "figures" / "runtime.png", "Sampling time per scene against the number of supported floor cells (noise). Each mark is one scene. "
                 "Binary and probabilistic marks overlap because they do the same work."),
          md_file(R / "U1" / "efficiency.md", shift=0)]
parts += ["<h2 id='bench'>Controlled benchmark</h2>",
          figure(R / "benchmark" / "figures" / "runtime.png", "Median time per scene. B3A and M2A use the same cells, and so do B3D and M2D."),
          md_file(R / "benchmark" / "benchmark.md", shift=0)]
parts += ["<h2 id='frozen'>Held-out freeze</h2>", md_file(R / "heldout_freeze" / "FROZEN.md", shift=2)]

parts.append("</body></html>")
(R / "report.html").write_text("\n".join(parts))
print("saved", R / "report.html", f"({(R / 'report.html').stat().st_size / 1e6:.1f} MB)")

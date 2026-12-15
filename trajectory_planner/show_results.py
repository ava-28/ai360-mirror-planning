"""Print the validation results as tables and save them as Markdown.

From the AI360 repository root:   python -m trajectory_planner.show_results

Reads  results/summaries/trajectory_planner_validation.json  (made by run_validation)
Writes results/tables/trajectory_planner_validation.md
       results/tables/trajectory_planner_validation.html  (tables + figures, self-contained)
"""
import base64
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "summaries" / "trajectory_planner_validation.json"
FIG_DIR = ROOT / "results" / "figures" / "trajectory_planner"
TABLE_MD = ROOT / "results" / "tables" / "trajectory_planner_validation.md"
TABLE_HTML = ROOT / "results" / "tables" / "trajectory_planner_validation.html"


def text_table(headers, rows):
    """Box-drawn table for the terminal."""
    widths = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
    line = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def fmt(r):
        return "| " + " | ".join(str(x).ljust(w) for x, w in zip(r, widths)) + " |"

    return "\n".join([line, fmt(headers), line.replace("-", "=")] + [fmt(r) for r in rows] + [line])


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def build_tables(d):
    u = d["unguided_recovery"]
    cfg = d["config"]
    tables = []

    max_fd = max(d["score_fd_max_rel_error"].values())
    tables.append(("1. Correctness checks", ["Check", "Result", "Target", "Pass"], [
        ["Endpoint max abs error (m)", f"{d['endpoint_max_abs_error']:.1e}", "0", d["endpoint_max_abs_error"] == 0],
        ["Score vs finite diff, max rel error", f"{max_fd:.1e}", "< 1e-5", max_fd < 1e-5],
        ["Same seed twice gives identical output", d["reproducible_same_seed"], "True", d["reproducible_same_seed"]],
        ["Mode TV distance, reverse EM vs prior", f"{u['tv_em_vs_prior']:.4f}", "< 0.05", u["tv_em_vs_prior"] < 0.05],
        ["Lateral std ratio, reverse EM / true", f"{u['lateral_std_ratio_em_over_true_middle_half']:.3f}",
         "0.95 to 1.05", 0.95 < u["lateral_std_ratio_em_over_true_middle_half"] < 1.05],
    ]))

    tables.append(("2. Score vs finite differences, by diffusion time t",
                   ["t", "max relative error"],
                   [[t, f"{e:.2e}"] for t, e in d["score_fd_max_rel_error"].items()]))

    rows = [[f"{o:+.1f}", f"{p:.3f}", f"{ex:.3f}", f"{em:.3f}"]
            for o, p, ex, em in zip(cfg["offsets"], u["mode_freq_prior"],
                                    u["mode_freq_exact_samples"], u["mode_freq_em"])]
    rows.append(["TV to prior", "0", f"{u['tv_exact_samples_vs_prior']:.4f}", f"{u['tv_em_vs_prior']:.4f}"])
    rows.append(["lateral std / true", "1", f"{u['lateral_std_ratio_exact_over_true_middle_half']:.3f}",
                 f"{u['lateral_std_ratio_em_over_true_middle_half']:.3f}"])
    rows.append(["collision rate", "", f"{u['collision_rate_exact_samples']:.3f}", f"{u['collision_rate_em']:.3f}"])
    tables.append((f"3. Unguided recovery ({cfg['n_samples']} samples, {cfg['n_steps']} steps)",
                   ["Template offset (m)", "Prior pi_m", "Exact samples", "Reverse EM"], rows))

    rows = []
    for r in d["guidance_sweep"]:
        ci = r.get("collision_rate_95ci")
        ci_s = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""
        rows.append([r["lambda"], "yes" if r["use_jacobian"] else "no", f"{r['collision_rate']:.4f}", ci_s,
                     f"{r['mean_path_length']:.3f}", f"{r['median_clearance']:.3f}"])
    tables.append(("4. Guidance sweep (straight line = 4.000 m)",
                   ["lambda", "Jacobian", "Collision rate", "95% CI", "Mean path (m)", "Median clearance (m)"],
                   rows))

    rows = [[r["lambda"]] + [f"{f:.3f}" for f in r["mode_freq"]]
            for r in d["guidance_sweep"] if "mode_freq" in r]
    tables.append(("5. Mode frequencies under guidance",
                   ["lambda"] + [f"offset {o:+.1f}" for o in cfg["offsets"]], rows))
    return tables


CSS = """
body { font-family: -apple-system, Helvetica, Arial, sans-serif; max-width: 1100px; margin: 2em auto;
       padding: 0 1em; color: #222; }
h1 { font-size: 1.6em; } h2 { font-size: 1.15em; margin-top: 2em; }
table { border-collapse: collapse; margin: 0.5em 0 1em; font-size: 0.92em; }
th, td { border: 1px solid #ccc; padding: 6px 12px; text-align: right; }
th { background: #f2f2f2; } td:first-child, th:first-child { text-align: left; }
tr:nth-child(even) td { background: #fafafa; }
.pass { color: #1a7f37; font-weight: 600; } .fail { color: #cf222e; font-weight: 600; }
img { max-width: 100%; border: 1px solid #ddd; margin: 0.5em 0 1.5em; }
.meta { color: #666; font-size: 0.9em; }
"""


def html_cell(x):
    if x is True:
        return '<td class="pass">pass</td>'
    if x is False:
        return '<td class="fail">fail</td>'
    return f"<td>{html.escape(str(x))}</td>"


def html_table(headers, rows):
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(html_cell(x) for x in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def write_html(d, tables):
    """Self-contained HTML report: tables plus the figures embedded as base64."""
    cfg = d["config"]
    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'>"
             f"<title>Trajectory planner validation</title><style>{CSS}</style></head><body>",
             "<h1>Trajectory planner validation</h1>",
             f"<p class='meta'>H = {cfg['H']} waypoints, start {cfg['start']}, goal {cfg['goal']}, "
             f"offsets {cfg['offsets']} m, {cfg['n_samples']} samples, {cfg['n_steps']} Euler-Maruyama steps. "
             f"Obstacle {cfg['obstacle']}, robot radius {cfg['robot_radius']} m. "
             f"Source: <code>{SUMMARY.relative_to(ROOT)}</code>.</p>"]
    for title, headers, rows in tables:
        parts += [f"<h2>{html.escape(title)}</h2>", html_table(headers, rows)]
    figs = sorted(FIG_DIR.glob("*.png"))
    if figs:
        parts.append("<h2>Figures</h2>")
        for f in figs:
            b64 = base64.b64encode(f.read_bytes()).decode()
            parts += [f"<p class='meta'>{f.name}</p>", f"<img src='data:image/png;base64,{b64}'>"]
    parts.append("</body></html>")
    TABLE_HTML.write_text("\n".join(parts))


def main():
    d = json.loads(SUMMARY.read_text())
    tables = build_tables(d)
    for title, headers, rows in tables:
        print(f"\n{title}\n{text_table(headers, rows)}")
    write_html(d, tables)
    print(f"\nsaved {TABLE_HTML.relative_to(ROOT)}   (open it with:  open {TABLE_HTML.relative_to(ROOT)})")

    TABLE_MD.parent.mkdir(parents=True, exist_ok=True)
    md = ["# Trajectory planner validation", "",
          f"Generated by `python -m trajectory_planner.show_results` from `{SUMMARY.relative_to(ROOT)}`.", ""]
    for title, headers, rows in tables:
        md += [f"## {title}", "", md_table(headers, rows), ""]
    TABLE_MD.write_text("\n".join(md))
    print(f"\nsaved {TABLE_MD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

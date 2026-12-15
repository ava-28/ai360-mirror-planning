# One HTML page with the E1 tables, training runs and figures (images embedded).
#   python -m experiments.E1_detector.make_report --out results/E1

import argparse
import base64
import html
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="results/E1")
parser.add_argument("--checkpoints", default="checkpoints")
args = parser.parse_args()
out = Path(args.out)


def md_to_html(md):
    # just enough markdown for e1_table.md: headings and pipe tables
    lines, table = [], []

    def flush():
        if table:
            head, *rows = [r.strip("|").split("|") for r in table if not set(r) <= set("|-")]
            lines.append("<table><tr>" + "".join(f"<th>{html.escape(c.strip())}</th>" for c in head) + "</tr>"
                         + "".join("<tr>" + "".join(f"<td>{html.escape(c.strip())}</td>" for c in r) + "</tr>"
                                   for r in rows) + "</table>")
            table.clear()

    for line in md.splitlines():
        if line.startswith("|"):
            table.append(line)
            continue
        flush()
        if line.startswith("## "):
            lines.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("# "):
            continue
        elif line.strip():
            lines.append(f"<p>{html.escape(line)}</p>")
    flush()
    return "\n".join(lines)


parts = ["<!DOCTYPE html><html><head><meta charset='utf-8'><title>E1 results</title><style>",
         "body{font-family:-apple-system,Helvetica,sans-serif;max-width:1150px;margin:2em auto;padding:0 1em;color:#222}",
         "table{border-collapse:collapse;margin:.5em 0 1.5em;font-size:.9em}",
         "th,td{border:1px solid #ccc;padding:5px 10px;text-align:right}th{background:#f2f2f2}",
         "td:first-child,th:first-child{text-align:left}img{max-width:100%;border:1px solid #ddd;margin:.5em 0 1.5em}",
         "</style></head><body><h1>E1: mirror detector quality and calibration</h1>"]

runs = sorted(Path(args.checkpoints).glob("segformer_seed*/run_info.json"))
if runs:
    parts.append("<h2>Fine-tuning runs</h2><table><tr><th>run</th><th>hardware</th><th>epochs</th><th>batch</th>"
                 "<th>lr</th><th>best epoch</th><th>best val IoU</th><th>minutes</th></tr>")
    for f in runs:
        r = json.loads(f.read_text())
        parts.append(f"<tr><td>{f.parent.name}</td><td>{r['hardware']}</td><td>{r['epochs']}</td>"
                     f"<td>{r['batch_size']}</td><td>{r['lr']}</td><td>{r['best_epoch']}</td>"
                     f"<td>{r['best_val_iou']:.4f}</td><td>{r['total_minutes']:.1f}</td></tr>")
    parts.append("</table>")

if (out / "e1_table.md").exists():
    parts.append(md_to_html((out / "e1_table.md").read_text()))

for name, title in [("training_curves", "Training and validation curves"),
                    ("reliability_test", "Reliability diagrams (test)"),
                    ("qualitative_test", "Examples (test): RGB, ground truth, P(mirror)")]:
    f = out / "figures" / f"{name}.png"
    if f.exists():
        b64 = base64.b64encode(f.read_bytes()).decode()
        parts.append(f"<h2>{title}</h2><img src='data:image/png;base64,{b64}'>")

parts.append("</body></html>")
(out / "report.html").write_text("\n".join(parts))
print("saved", out / "report.html")

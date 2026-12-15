# Figures and text for the ablation and the benchmark.
#   python -m experiments.U1_ablation.report
# Writes results/U1_ablation/{ablation.md, figures/*.png} and results/benchmark/{benchmark.md, figures/runtime.png}
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.U1_ablation.common import ARMS, BINARY_WINS, FIVE, LAMBDAS, OUT

BM = Path("results/benchmark")
r = json.loads((OUT / "ablation.json").read_text())
b = json.loads((BM / "benchmark.json").read_text())
NAME = {"binary": "binary (B3D)", "low_muted": "unsure cells muted", "uniform": "all cells muted equally", "probabilistic": "probabilistic (M2D)", "high_muted": "confident cells muted"}
COLOR = {"binary": "#D55E00", "low_muted": "#0072B2", "uniform": "#E69F00", "probabilistic": "#009E73", "high_muted": "0.55"}
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left", "savefig.dpi": 220, "savefig.bbox": "tight"})
(OUT / "figures").mkdir(exist_ok=True)
(BM / "figures").mkdir(exist_ok=True)


def diff(kind, a, c):
    return [x for x in r["differences"][kind] if x["A"] == a and x["B"] == c][0]


def ci(x):
    return f"{x['estimate']:+.1f} [{x['lo']:+.1f}, {x['hi']:+.1f}]"


# ---------------------------------------------------------------- figure 1: curves and differences
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.1, 1]})
ax = axes[0]
for a in ARMS:
    p = [x for x in r["points"] if x["arm"] == a]
    ax.plot([x["extra_path"] for x in p], [x["collision"] for x in p], "o-" if a != "uniform" else "s--", color=COLOR[a], ms=5, lw=1.6, label=NAME[a])
ax.axvline(0.25, color="0.8", lw=0.8, zorder=0)
ax.set_xlabel("extra path length (m)")
ax.set_ylabel("collision rate (%)")
ax.set_title("Muting only the unsure cells moves the whole curve down")
ax.set_ylim(8, 20.5)
ax.legend(loc="upper right", ncol=2)
ax = axes[1]
rows = [("low_muted", "binary"), ("uniform", "binary"), ("high_muted", "binary"), ("probabilistic", "binary"), ("low_muted", "uniform"), ("low_muted", "probabilistic")]
SHORT = {"binary": "binary", "low_muted": "unsure muted", "uniform": "all muted equally", "probabilistic": "probabilistic", "high_muted": "confident muted"}
for k, (a, c) in enumerate(rows):
    x = diff("matched", a, c)
    y = len(rows) - k
    ax.plot([x["lo"], x["hi"]], [y, y], color=COLOR[a], lw=2)
    ax.plot(x["estimate"], y, "o", color=COLOR[a], ms=6)
ax.axvline(0, color="0.6", lw=0.8)
ax.set_yticks(range(len(rows), 0, -1), [f"{SHORT[a]} − {SHORT[c]}" for a, c in rows])
ax.set_ylim(0.4, len(rows) + 0.6)
ax.set_xlabel("collision difference at 0.25 m extra path (points)")
ax.set_title("Differences with 95% intervals")
fig.tight_layout()
fig.savefig(OUT / "figures" / "ablation.png")
plt.close(fig)

# ---------------------------------------------------------------- figure 2: the ten scenes
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6), sharey=True)
for ax, key, title in [(axes[0], "seeds", "500 steps, mean of five seeds"), (axes[1], "1000", "1000 steps, one seed")]:
    M = np.array([[np.mean([t[a]] + t[f"{a}_seeds"]) if key == "seeds" else t[f"{a}_1000"] for a in ARMS] for t in r["ten"]])
    ax.imshow(100 * M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{100 * M[i, j]:.0f}", ha="center", va="center", color="w" if M[i, j] > 0.55 else "k", fontsize=9)
    ax.axhline(4.5, color="k", lw=1)
    ax.set_xticks(range(5), ["binary", "unsure\nmuted", "all muted\nequally", "proba-\nbilistic", "confident\nmuted"])
    ax.set_yticks(range(10), [t["scene"][4:] for t in r["ten"]])
    ax.set_title(title)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
axes[1].text(4.65, 2, "influential", rotation=270, va="center")
axes[1].text(4.65, 7, "binary wins", rotation=270, va="center")
fig.tight_layout()
fig.savefig(OUT / "figures" / "ten_scenes.png")
plt.close(fig)

# ---------------------------------------------------------------- figure 3: benchmark
MET = ["B3A@0.5", "M2A@0.5", "B3D@0.05", "M2D@0.05"]
LAB = ["B3A\nbinary", "M2A\nprobabilistic", "B3D\nbinary", "M2D\nprobabilistic"]
det = b["detector_ms"]["cpu 1 thread"]["median"] / 1000
fig, ax = plt.subplots(figsize=(6.4, 2.9))
left = np.zeros(4)
for part, lab, col in [("det", "detector (CPU)", "#CC79A7"), ("projection", "projection", "0.35"), ("prior", "prior score", "#56B4E9"), ("gradient", "guidance gradient", "#0072B2")]:
    v = np.array([det if part == "det" else b["methods"][m][part] for m in MET])
    ax.barh(range(4), v, left=left, color=col, height=0.6, label=lab)
    left += v
ax.set_yticks(range(4), LAB)
ax.invert_yaxis()
ax.set_xlabel("median time per scene (s)")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=4)
fig.savefig(BM / "figures" / "runtime.png")
plt.close(fig)

# ---------------------------------------------------------------- text
g = {x["arm"]: x for x in r["gradient"]}
de = {x["arm"]: x for x in r["deformation"]}
cp = r["collided_paths_lambda1"]
sh = r["share_explained"]["matched, low_muted"]
sh1 = r["share_explained"]["lambda 1, low_muted"]
L = ["Exploratory: the idea and the 0.9 threshold come from the same scenes. The rules were fixed in `experiments/U1_ablation/DESIGN.md` before any run. All 2,764 runs finished.", "",
     f"**Short answer.** Muting only the cells the detector is unsure about removes {-diff('matched', 'low_muted', 'binary')['estimate']:.1f} of the {-diff('matched', 'probabilistic', 'binary')['estimate']:.1f} points that probabilistic guidance gains, "
     f"or {sh['estimate']:.0f}% [{sh['lo']:.0f}, {sh['hi']:.0f}]. Muting every cell equally, with the same total push, gains nothing. So the gain comes from which cells are muted, not from weaker guidance. "
     "Most of it comes from three scenes.", "",
     "### What was changed", "",
     "Geometry, cells, detector outputs, starting noise, steps and seeds are identical. Only the cell weights differ. A cell's binary push is multiplied by:", "",
     "| arm | unsure cells, p < 0.9 | confident cells, p of 0.9 or more |", "|---|---|---|",
     "| binary (B3D) | 1 | 1 |", "| unsure cells muted | rho(p) | 1 |", "| all cells muted equally (control) | alpha | alpha |", "| probabilistic (M2D) | rho(p) | rho(p) |", "| confident cells muted (extra arm) | 1 | rho(p) |", "",
     f"Here rho(p) = log(1 - p) / log(1 - 0.999). For each scene, alpha makes the control push as hard as the unsure-muted arm (median {r['alpha']['median']:.2f}; above 1 in {r['alpha']['above_1']} scenes).", "",
     "### Why equal muting is the right control", "",
     "Write the binary sideways push as H + U, from confident and unsure cells. Equal muting gives alpha (H + U): smaller or larger, but always the same direction. Muting unsure cells gives about H + rho U. "
     "When U opposes H and is larger, binary pushes the wrong way, equal muting still does, and unsure-muting turns it around.", "",
     "### Results, 154 noise scenes", "",
     "| arm | collisions at 0.25 m extra path | collisions at lambda 1 | extra path at lambda 1 | push size vs binary | push direction vs binary (cosine) | push to the safer side |", "|---|---|---|---|---|---|---|"]
for a in ARMS:
    L.append(f"| {NAME[a]} | {r['rates']['matched'][a]['estimate']:.1f}% | {r['rates']['lambda 1'][a]['estimate']:.1f}% | {100 * de[a]['extra_path']:.0f} cm | {g[a]['norm_ratio']:.2f} | {g[a]['cos_binary']:.2f} | {g[a]['safe_side']} of {g[a]['active']} |")
L += ["", "| comparison | at 0.25 m extra path (points) | at lambda 1 (points) |", "|---|---|---|"]
for a, c in [("low_muted", "binary"), ("uniform", "binary"), ("high_muted", "binary"), ("probabilistic", "binary"), ("low_muted", "uniform"), ("low_muted", "probabilistic")]:
    L.append(f"| {NAME[a]} minus {NAME[c]} | {ci(diff('matched', a, c))} | {ci(diff('lambda 1', a, c))} |")
L += ["", f"Rules fixed in advance: (1) unsure-muting beats binary and the control, met. (2) It explains at least half of the gain, met by the estimate ({sh['estimate']:.0f}%), but the interval allows less. "
      "(3) Weaker guidance alone is enough, rejected.", "",
      f"About {100 - diff('matched', 'probabilistic', 'binary')['available'] * 100:.0f}% of bootstrap draws for probabilistic minus binary never reach 0.25 m, because lambda stops at 2, and are left out. The lambda 1 column uses every draw and agrees.", "",
      "### Path deformation (lambda 1)", "",
      "| arm | colliding paths | of which stretched | all stretched paths | longest step | roughness | distance from the unguided path |", "|---|---|---|---|---|---|---|"]
for a in ARMS:
    L.append(f"| {NAME[a]} | {cp[a]['collided']} | {cp[a]['stretched']} | {de[a]['stretched']:.1%} | {100 * de[a]['longest_step']:.1f} cm | {100 * de[a]['roughness']:.2f} cm | {100 * de[a]['displacement']:.0f} cm |")
L += ["", f"Equal muting cut stretched collisions from {cp['binary']['stretched']} to {cp['uniform']['stretched']}, yet total collisions rose from {cp['binary']['collided']} to {cp['uniform']['collided']}. "
      "So stretching looks like a symptom of a bad route, not the cause. This corrects the earlier reading in 'Why it helps'.", "",
      "### The ten selected scenes", "",
      "- **010166, 010429, 010392:** unsure-muting alone takes collisions to 0%, at 500 and 1000 steps and with all five seeds. Equal muting leaves them at 94% to 100%. These three scenes make up 92% of the net effect at lambda 1.",
      "- **010070, 010164:** unsure-muting does not fix them (81% and 62%, mean of five seeds). Full probabilistic weighting does (2% and 0%), so confident cells must be muted too.",
      "- **Binary-wins scenes:** the binary advantage shrinks from about 14 points with the U1 seed to about 7 with four new seeds, so part of it was chance.", "",
      "### Numerical sensitivity", "",
      f"- The main pattern holds at 1000 steps. The largest change for probabilistic guidance is 010070, from 0% to 25%.",
      f"- Rerunning the two U1 methods on another system reproduced {r['repeat_of_U1']['probabilistic']['same']} of {r['repeat_of_U1']['probabilistic']['runs']} probabilistic scene results and {r['repeat_of_U1']['binary']['same']} of {r['repeat_of_U1']['binary']['runs']} binary ones exactly. The largest gap was "
      f"{100 * r['repeat_of_U1']['binary']['largest']:.0f} points. Binary guidance is the less stable one.", "",
      "### What is causal and what is not", "",
      "- **Causal evidence, in this simulator and these scenes:** lowering the weight of unsure cells lowers collisions. Nothing else differed, and equal muting did not help.",
      "- **Supporting evidence only:** that the pathway is a push to the wrong side. Sideways push fits 010166 and 010392. It does not fit 010429, where binary pushes the right way and still collides, or 010164, where muting corrects the push but most paths still collide.",
      "- **Not shown:** that this holds on new scenes, under blur, with other detectors or on real images. The scenes and threshold were chosen after seeing the data, and three scenes carry most of the effect."]
(OUT / "ablation.md").write_text("\n".join(L) + "\n")

m = b["methods"]
ra = {(x["A"], x["B"]): x for x in b["ratios"]}
mem = {(x["map"], x["method"]): x for x in b["memory"]}
d1, d4 = b["detector_ms"]["cpu 1 thread"], b["detector_ms"]["cpu 4 threads"]
COL = ["B1"] + MET
f = lambda x, d=0: f"{1000 * x:,.{d}f} ms"
K = [f"600 timings: 24 noise scenes, 5 methods, 5 repeats in random order, one process and one math thread, warm-ups thrown away. The timed sampler gave exactly the same paths as the production sampler.", "",
     f"**Short answer.** Probabilistic guidance costs the same as binary guidance on the same cells. The time ratio is {ra['M2A@0.5', 'B3A@0.5']['ratio']:.3f} for M2A vs B3A and {ra['M2D@0.05', 'B3D@0.05']['ratio']:.3f} for M2D vs B3D, both inside the 5% margin set in advance. Memory is the same too.", "",
     "### Median time per scene", "", "| stage | " + " | ".join(x.split("@")[0] if x != "B1" else "B1 (no guidance)" for x in COL) + " |", "|---|---|---|---|---|---|",
     f"| image loading | " + " | ".join([f"{d1['load']:.0f} ms"] * 5) + " |",
     f"| detector, CPU, 1 thread | not used | " + " | ".join([f"{d1['median']:.0f} ms"] * 4) + " |",
     "| projection | none | " + " | ".join(f(m[x]["projection"], 1) for x in MET) + " |",
     "| weight setup | none | " + " | ".join(f(m[x]["weights"], 2) for x in MET) + " |",
     "| sampling: guidance gradient | none | " + " | ".join(f(m[x]["gradient"]) for x in MET) + " |",
     "| sampling: prior score | " + " | ".join(f(m[x]["prior"]) for x in COL) + " |",
     "| sampling: everything else | " + " | ".join(f(m[x]["sampler_other"]) for x in COL) + " |",
     "| **planning total** | " + " | ".join(f"**{f(m[x]['total'])}**" for x in COL) + " |",
     "| **end to end, with loading and detector** | not used | " + " | ".join(f"**{f(m[x]['total'] + (d1['median'] + d1['load']) / 1000)}**" for x in MET) + " |",
     "| quartiles across scenes (planning) | " + " | ".join(f"{1000 * m[x]['q25']:,.0f} to {1000 * m[x]['q75']:,.0f}" for x in COL) + " |",
     "| spread between repeats (SD / mean) | " + " | ".join(f"{m[x]['repeat_cv']:.1%}" for x in COL) + " |",
     "| supported cells (median) | " + " | ".join(f"{m[x]['cells']:.0f}" for x in COL) + " |", "",
     "Medians of the stages need not add up to the median total. B1's image loading row is shown only for comparison, since it uses no image.", "",
     "### Relative cost", "", "| comparison | time ratio | 90% interval | reading |", "|---|---|---|---|"]
K = [x.replace("| image loading | " + " | ".join([f"{d1['load']:.0f} ms"] * 5), "| image loading | not used | " + " | ".join([f"{d1['load']:.0f} ms"] * 4)) for x in K]
K = [x.replace(" B1's image loading row is shown only for comparison, since it uses no image.", "") for x in K]
for a, c, txt in [("M2A@0.5", "B3A@0.5", "same cells: equal cost"), ("M2D@0.05", "B3D@0.05", "same cells: equal cost"), ("B3D@0.05", "B3A@0.5", "more cells: slower"), ("M2D@0.05", "B3A@0.5", "more cells: slower")]:
    x = ra[a, c]
    K.append(f"| {a} vs {c} | {x['ratio']:.3f} | {x['lo90']:.3f} to {x['hi90']:.3f} | {txt} |")
K += ["", "### Peak memory of the planner", "", "| map | " + " | ".join(x.split("@")[0] for x in COL) + " |", "|---|---|---|---|---|---|"]
for s in ["small", "middle", "large"]:
    K.append(f"| {s} | " + " | ".join(f"{mem[s, x]['peak_mb']:.0f} MB" for x in COL) + " |")
K += ["", "About 78 MB of that is Python and its libraries. Memory grows with the number of cells, not with the weighting.", "",
      "### Why the cost is equal", "",
      "The log weights are computed once, in about 0.14 ms, and then both methods run the same arithmetic on the same cells. Each step costs O(nHK), for n paths, H waypoints and K cells. "
      f"That gradient takes {m['M2D@0.05']['gradient_share']:.0%} of the sampling time. The earlier section's 98% was an estimate; this is measured.", "",
      "### Limits", "",
      "- It ran on a Linux virtual machine on the MacBook. Ratios should carry over to macOS better than the absolute times.",
      f"- The detector was timed on the CPU ({d1['median']:.0f} ms on one thread, {d4['median']:.0f} ms on four). The Mac's GPU cannot be reached from the virtual machine, so GPU time was not measured.",
      "- Memory excludes the detector."]
(BM / "benchmark.md").write_text("\n".join(K) + "\n")
print("saved")

# Writes results/U1/explain.md and results/U1/efficiency.md from explain.json and efficiency.json.
#   python -m experiments.U1.explain_report
import json

from experiments.U1.u1_config import OUT

r = json.loads((OUT / "explain" / "explain.json").read_text())
e = json.loads((OUT / "explain" / "efficiency.json").read_text())


def ci(x, d=1):
    return f"{x['estimate']:+.{d}f} [{x['lo']:+.{d}f}, {x['hi']:+.{d}f}]"


def get(rows, **kw):
    return [x for x in rows if all(x[k] == v for k, v in kw.items())][0]


# the pre-specified tests keep the interval from the main U1 analysis
for t in json.loads((OUT / "u1_results.json").read_text())["primary"]:
    for x in r["sensitivity"]:
        if x["condition"] == t["condition"] and x["A"] == t["A"] and x["B"] == t["B"]:
            x["all"].update(estimate=100 * t["estimate"], lo=100 * t["lo"], hi=100 * t["hi"])
push = get(r["push"], condition="noise_0.05", support="D")
blur = get(r["push"], condition="blur_2", support="D")
low_right = push["right_p_lt_0.5"] + push["right_p_0.5_0.9"]
low_all = low_right + push["wrong_p_lt_0.5"] + push["wrong_p_0.5_0.9"]
hi = lambda x: x["right_p_ge_0.9"] / (x["right_p_ge_0.9"] + x["wrong_p_ge_0.9"])
st = {(x["condition"], x["method"]): x for x in r["stretch"]}
sB, sM = st["noise_0.05", "B3D@0.05"], st["noise_0.05", "M2D@0.05"]
mo = get(r["map_only"], condition="noise_0.05", support="D")
sh = list(r["top5_share"].values())
rel = {(x["condition"], x["bin"]): x for x in r["reliability"]}
low = r["low_columns_real"]
kind = {(x["condition"], x["kind"]): x for x in r["detection_kinds"]}
main = get(r["sensitivity"], condition="noise_0.05", A="M2D@0.05", B="B3D@0.05")
fair = get(r["sensitivity"], condition="noise_0.05", A="M2D@0.05", B="B3A@0.5")
same = get(r["sensitivity"], condition="noise_0.05", A="M2A@0.5", B="B3A@0.5")

L = ["All of this is exploratory: it was done after seeing the U1 results, on the same validation scenes. B3 = binary weights, "
     "M2 = probability weights; A = columns above 0.5, D = also columns between 0.05 and 0.5.", "",
     "**Short answer.** Probability weighting helps under noise because it mutes cells the detector is unsure about. Those cells "
     "push the planner toward the wrong side about as often as the right one. With binary weights they sometimes send the "
     "whole batch of paths to the wrong side of the mirror, and strong repulsion then stretches the paths straight through it.", "",
     "### The math (verified in the code)", "",
     "Both methods use the same cells, and the guidance gradient is a sum over cells: g = sum of v_c times the gradient of w_c. The only "
     "difference is v_c, which is log(1 - 0.999) for every cell in B3 and log(1 - p_c) in M2. So each cell's push in M2 is its push in B3 times", "",
     "`rho(p) = log(1 - p) / log(1 - 0.999)`", "",
     "which is 0.7% at p = 0.05, 10% at p = 0.5, 33% at p = 0.9 and 100% at p = 0.999. M2 can only turn cells down. The guidance strength "
     "lambda turns all cells up or down together, so no lambda makes B3 behave like M2 unless every cell has the same p.", "",
     "### The five influential scenes (noise, lambda = 1)", "",
     f"These five carry {sh[0]:.0%} of the net effect in the main test (matched path length). The 90% quoted earlier holds only at lambda = 1; "
     f"across all lambdas, the five largest contributors carry {min(sh):.0%} to {max(sh):.0%}.", "",
     "| scene | mirror | no perception | B3A | M2A | B3D | M2D | binary push: confident / unsure cells | M2D push: confident / unsure cells |",
     "|---|---|---|---|---|---|---|---|---|"]
for x in r["five"]:
    L.append(f"| {x['scene']} | {x['stratum']} | {x['B1']:.0%} | {x['B3A@0.5']:.0%} | {x['M2A@0.5']:.0%} | {x['B3D@0.05']:.0%} | {x['M2D@0.05']:.0%} | "
             f"{x['B3D_push_p_ge_0.9']:+.0f} / {x['B3D_push_p_lt_0.9']:+.0f} | {x['M2D_push_p_ge_0.9']:+.0f} / {x['M2D_push_p_lt_0.9']:+.0f} |")
L += ["", "Percentages are collision rates. Push is sideways, before the route is chosen: plus is toward the safer side. Confident cells have p of at least 0.9.", "",
      "- In 010166, 010392 and 010164 the unsure cells outweigh the confident ones under binary weights, so the total push points to the riskier side. M2 reverses it.",
      "- In 010070 the wrong-way push shrinks from 214 to 5 but does not reverse. In 010429 the push is right for both, so this mechanism does not explain that scene.",
      "- In 010166 and 010429 the normal binary method (B3A) is already perfect. Only the 0.05 cutoff breaks it.",
      "- Many unsure cells come from the mirror's side edges, which project to streaks behind the mirror. The streaks close off the way around it.", "",
      "### Does weighting reduce excessive repulsion? Yes, in three checks", "",
      f"1. **Direction of push, all scenes.** In {push['scenes']} scenes one side is clearly safer. M2 turned a wrong-way push into a right-way push in "
      f"{push['to_safe']} scenes and did the opposite in {push['to_wrong']}. Collisions changed by {push['dC_to_safe']:+.0f} points in those {push['to_safe']} scenes and "
      f"{push['dC_rest']:+.1f} in the other {push['scenes'] - push['to_safe']}.",
      f"2. **Which cells are muted.** Confident cells push the right way {hi(push):.0%} of the time (by total push). Cells below 0.9 do so {low_right / low_all:.0%} of the time, "
      f"no better than a coin flip. M2 keeps {push['kept_p_ge_0.9']:.0%} of the first and {push['kept_p_lt_0.5']:.0%} to {push['kept_p_0.5_0.9']:.0%} of the second.",
      f"3. **Stretched paths.** At lambda = 1, B3D has {sB['collided']} collisions and M2D {sM['collided']}. Paths with a step of 0.20 m or more (typical: 0.11 m) make up "
      f"{sB['stretched_0.2'] - sM['stretched_0.2']} of the {sB['collided'] - sM['collided']} extra ones. With cutoffs from 0.16 to 0.25 m, the gap in stretched collisions is "
      f"{sB['stretched_0.25'] - sM['stretched_0.25']} to {sB['stretched_0.16'] - sM['stretched_0.16']}.", "",
      f"A fourth check was inconclusive: scoring fixed paths with each cost map, without the sampler, gave {mo['diff']:+.1f} points [{mo['lo']:+.1f}, {mo['hi']:+.1f}].", "",
      "### Where binary weights win", "",
      "| scene | mirror | B3D | M2D | effect on the total (points) |", "|---|---|---|---|---|"]
for x in r["binary_better"]:
    L.append(f"| {x['scene']} | {x['stratum']} | {x['B3D@0.05']:.0%} | {x['M2D@0.05']:.0%} | {x['contribution_pp']:+.2f} |")
L += ["", f"Binary is better in {main['worse']} noise scenes, {0.5:.1f} points in total. Eight of them are raised mirrors, which the projection places too far back. "
      "There, a stronger push happens to make up for the location error. Under blur, the clearest case is 010222: the detector gives the real mirror only about 11%, so M2 almost ignores it.", "",
      "### Sensitivity (exploratory)", "",
      "Collision difference in percentage points at matched path length. Dropping the most favorable scenes always shrinks an effect, so the last column, which drops both ends, is fairer.", "",
      "| images | comparison | scenes better / worse | all 154 scenes | without the five | without 5 best and 5 worst |", "|---|---|---|---|---|---|"]
for x in r["sensitivity"]:
    c = x["without_5_best_5_worst"]
    L.append(f"| {'noise' if x['condition'].startswith('noise') else 'blur'} | {x['A']} vs {x['B']} | {x['better']} / {x['worse']} | {ci(x['all'])} | {ci(x['without_five'])} | "
             + (ci(c) if c["available"] >= 0.95 else "unavailable") + " |")
nb = r["noise_minus_blur"]
L += ["", f"Without the five scenes the noise effect drops to about a third but does not vanish. Against the normal binary method, M2D is better in {fair['better']} scenes and worse in {fair['worse']}.", "",
      "### Why noise and not blur", "",
      f"1. **Faint evidence means different things.** Of the columns between 0.05 and 0.5, {low['noise_0.05']['share_real']:.0%} really contain the mirror under noise and "
      f"{low['blur_2']['share_real']:.0%} under blur. A column the detector gives about 11% is real {rel['noise_0.05', '0.05-0.2']['real']:.0%} of the time under noise and "
      f"{rel['blur_2', '0.05-0.2']['real']:.0%} under blur. Muting it is right in the first case and often wrong in the second.",
      f"2. **Often there is nothing to weight.** Under blur, {kind['blur_2', 'nothing']['scenes']} scenes have no usable detection and {kind['blur_2', 'faint only']['scenes']} have only faint evidence. "
      f"They hold {kind['blur_2', 'nothing']['share_of_collisions'] + kind['blur_2', 'faint only']['share_of_collisions']:.0%} of M2D's collisions. Under noise, {kind['noise_0.05', 'nothing']['scenes']} scenes have no detection.",
      f"3. **Confident cells are also worse.** They push the right way {hi(push):.0%} of the time under noise and {hi(blur):.0%} under blur. Weighting cannot fix confident mistakes.", "",
      f"The two effects are not proven different: noise minus blur is {ci(nb)} points, which just includes zero.", "",
      "### Verified, hypothesis, limits", "",
      "- **Verified:** the weighting formula, the push directions, the muting, the stretched paths, the confidence figures and the sensitivity table.",
      "- **Hypothesis:** that the wrong-way push causes the collisions. The link is strong, but it is an association. The causal test is to run binary weights with only the unsure cells muted (not run, needs approval).",
      f"- **Numerical stability:** replaying {r['replay']['runs']} finished runs on a different system (same code and seeds) changed the collision rate in {r['replay']['runs'] - r['replay']['same_rate']} of them, by up to "
      f"{100 * r['replay']['largest_rate_change']:.0f} points. Three of the five scenes (010070, 010164, 010392) are unstable. M2D stayed at 0% and B3D stayed above 60% in all five.",
      "- **Other limits:** one detector, one sampler seed per scene, simulation only. All 16 paths in a scene often take the same route, so a scene tends to be all or nothing."]
(OUT / "explain.md").write_text("\n".join(L) + "\n")

t = {(x["condition"], x["method"]): x for x in e["table"]}
ra = {(x["A"], x["B"]): x for x in e["ratios"]}
br = [x["ratio"] for x in e["ratio_by_condition"]]
N = "noise_0.05"
M = ["B3A@0.5", "M2A@0.5", "B3D@0.05", "M2D@0.05"]
K = ["**Short answer.** On the same cells, probability weighting costs the same as binary weighting: no difference larger than about 2%, which is the timing noise. "
     "Under noise it is safer at that cost, on validation scenes. Under blur no safety gain is established.", "",
     "### Time per scene (noise images, 16 paths, 500 steps)", "",
     "| stage | " + " | ".join(m.split("@")[0] for m in M) + " | how it is known |", "|---|---|---|---|---|---|",
     "| mirror detector | same | same | same | same | not logged; at most about 14 ms per image on the Mac GPU, from file times |",
     "| projection and guidance preprocessing (together) | " + " | ".join(f"{t[N, m]['other_minus_b1_ms']:.0f} ms" for m in M) + " | run time minus sampling minus the no-perception run; cannot be split |",
     "| diffusion sampling, scenes with a detection | " + " | ".join(f"{t[N, m]['sampling_mean']:.2f} s" for m in M) + " | logged |",
     "| planning end to end, all 200 scenes | " + " | ".join(f"{t[N, m]['end_to_end']:.2f} s" for m in M) + " | logged; detector not included |",
     "| supported floor cells | " + " | ".join(f"{t[N, m]['cells']:.0f}" for m in M) + " | logged |", "",
     f"Sampling without any guidance takes {e['b1_sampling_median']:.2f} s, so the guidance gradient is about 98% of the sampling time.", "",
     "### Same cells, steps and batch size", "",
     "| comparison | cells | time ratio |", "|---|---|---|",
     f"| M2A vs B3A | identical | {ra['M2A@0.5', 'B3A@0.5']['ratio']:.3f} |",
     f"| M2D vs B3D | identical | {ra['M2D@0.05', 'B3D@0.05']['ratio']:.3f} |",
     f"| B3D vs B3A | {100 * (ra['B3D@0.05', 'B3A@0.5']['cell_ratio'] - 1):.0f}% more | {ra['B3D@0.05', 'B3A@0.5']['ratio']:.2f} |", "",
     f"Ratios pair the same scene, condition and lambda. By condition, the first two range from {min(br):.2f} to {max(br):.2f} in both directions, which is the real uncertainty: "
     "U1 ran four processes at a time, so load differed between runs. The absolute times are inflated for the same reason.", "",
     "The time is set by the number of cells. It jumps by about 40% near 2,000 cells and again near 4,100, probably from memory and the code's block size (hypothesis).", "",
     "### Complexity, from the code", "",
     "n = 16 paths, H = 64 waypoints, K = about 2,000 cells, S = 500 steps, D = 124 coordinates, M = 5 routes.", "",
     "| part | B3 and M2 | extra work in M2 |", "|---|---|---|",
     "| projection, once per scene | scan of the 256 x 256 logits, then two dilations of the 400 x 400 grid over 177 offsets | one sigmoid per column, at most 256 |",
     "| cell weights, once per scene | log(1 - p) for K cells | none |",
     "| each sampling step | O(nHK) for the gradient, O(nD^2 + MD^2 + nMD) for the prior score | none |",
     "| whole run | O(S(nHK + nD^2 + MD^2 + nMD)), about 1 billion distances | none |", "",
     "The D methods also scan the logits a second time and fit a line to at most 256 points. Memory is O(nH min(K, 4096)).", "",
     "**Are the log weights precomputed? Yes.** `support_cells` computes log(1 - p) once per scene, before `sample` starts. The 500 steps only reuse that array. "
     "Binary weighting builds the same array, filled with a constant, and runs the same arithmetic.", "",
     "### Safety at equal cost (validation, noise)", "",
     "| comparison | collision difference (points) | time ratio | status |", "|---|---|---|---|",
     f"| M2D vs B3D, same cells | {ci(main['all'])} | {ra['M2D@0.05', 'B3D@0.05']['ratio']:.2f} | pre-specified test, Holm p = 0.008 |",
     f"| M2A vs B3A, same cells | {ci(same['all'])} | {ra['M2A@0.5', 'B3A@0.5']['ratio']:.2f} | exploratory |",
     f"| M2D vs B3A, more cells | {ci(fair['all'])} | about 1.10 | exploratory |", "",
     "### Proposed benchmark (not run, needs approval)", "",
     "- **Purpose:** separate the stages that the logs combine, and test whether M2 and B3 are equal within 5%.",
     "- **Setup:** one process, one math thread, Mac plugged in, nothing else running.",
     "- **Runs:** 24 noise scenes (8 small, 8 medium and 8 large maps), B1 plus the four methods, lambda = 1, 500 steps, 16 paths, 5 repeats in random order after a warm-up.",
     "- **Timed separately:** image loading, detector (CPU and GPU, one image at a time), projection, weight setup, prior score, guidance gradient, total.",
     "- **Check:** collision rates must match the finished U1 runs.",
     "- **Cost:** about 30 minutes."]
(OUT / "efficiency.md").write_text("\n".join(K) + "\n")
print("saved")

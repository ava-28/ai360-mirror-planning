# Human-readable report for the Phase 2 exploratory analysis (reads results.json only).
#   python -m experiments.heldout.phase2_report      -> results/heldout/exploratory_phase2/report.md
import json
from pathlib import Path

P2 = Path("results/heldout/exploratory_phase2")
r = json.loads((P2 / "results.json").read_text())
B = r["bootstrap"]["replicates"]


def pp(v):
    return f"{100 * v:+.2f}"


L = ["# Held-out runs: Phase 2 exploratory analysis", "",
     "**Post hoc and exploratory.** Specification fixed in SPEC.md before computation. The two pre-registered "
     "comparisons (results/heldout_freeze/FROZEN.md) remain unavailable and are not replaced by anything here.", "",
     f"Eligible mirror scenes: {r['eligible']['floor']} floor-contact, {r['eligible']['raised']} raised. Bootstrap: {B} "
     f"replicates (seed {r['bootstrap']['seed']}), scenes resampled within strata, same indices everywhere. Sign-flip test: "
     f"{r['signflip']['draws']} draws (seed {r['signflip']['seed']}). Point estimates reproduce results/heldout/configs.csv "
     f"(max difference {r['reproduction_max_abs_diff']:.1e}).", "",
     "## 1. Fixed family of 24 paired comparisons (lambda = 1)", "",
     "Collision rates and differences in percentage points; extra path and differences in cm. Intervals are marginal "
     "95% percentile intervals; only the Holm column accounts for multiplicity. Scenes: favouring A / favouring B / tied. "
     f"With {r['signflip']['draws']} sign flips a p-value near 0.0025 has Monte Carlo s.e. about 0.0005, so a Holm value "
     "near 0.05 cannot be resolved either way.", "",
     "| A vs B | condition | endpoint | mean A | mean B | A - B [95% CI] | s.e. | relative [95% CI] | scenes | p (sign flip) | Holm p |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
for f in r["family"]:
    L.append(f"| {f['A']} vs {f['B']} | {f['condition']} | {'collision' if f['ep'] == 'C' else 'extra path'} | "
             f"{100 * f['mean_A']:.2f} | {100 * f['mean_B']:.2f} | {pp(f['diff'])} [{pp(f['ci_lo'])}, {pp(f['ci_hi'])}] | "
             f"{100 * f['se']:.2f} | {100 * f['rel_diff']:+.1f}% [{100 * f['rel_ci_lo']:+.1f}, {100 * f['rel_ci_hi']:+.1f}] | "
             f"{f['scenes_favour_A']} / {f['scenes_favour_B']} / {f['ties']} | {f['p_signflip']:.4f} | {f['p_holm']:.3f} |")
L += ["", "## 2. Joint safety and efficiency (probabilistic vs binary)", "",
      "Share of bootstrap replicates in each quadrant. **These shares measure bootstrap stability; they are not posterior "
      "probabilities and not significance tests.** The formal joint claim uses an intersection-union test (both one-sided "
      "sign-flip p-values must be small; p = their maximum), Holm-corrected over these 6 tests.", "",
      "| A vs B | condition | dC (pp) | dE (cm) | both lower | fewer coll., longer | more coll., shorter | more coll., longer | p IUT | Holm p IUT |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for j in r["joint"]:
    L.append(f"| {j['A']} vs {j['B']} | {j['condition']} | {pp(j['dC'])} | {pp(j['dE'])} | {j['frac_both_negative']:.3f} | "
             f"{j['frac_fewer_coll_longer']:.3f} | {j['frac_more_coll_shorter']:.3f} | {j['frac_more_coll_longer']:.3f} | "
             f"{j['p_IUT']:.4f} | {j['p_IUT_holm']:.3f} |")
L += ["", "## 3. Pareto dominance uncertainty (measured points only, no tolerance)", "",
      "| condition | binary point | C | extra path (m) | dominated in the sample | share of replicates dominated |",
      "|---|---|---|---|---|---|"]
for d in sorted(r["dominance"], key=lambda d: d["bootstrap_frequency"]):
    L.append(f"| {d['condition']} | {d['binary']} lambda {d['lam']:g} | {d['C']:.4f} | {d['E']:.4f} | "
             f"{'yes' if d['descriptive_dominated'] else 'no'} | {d['bootstrap_frequency']:.3f} |")
dist = r["dominance_total_distribution"]
L += ["", "Number of the 18 points dominated, per replicate: " + ", ".join(f"{k}: {v}" for k, v in dist.items()) + ".",
      f"All 18 dominated in {r['frac_all_18']:.1%} of replicates; at least 17 in {r['frac_at_least_17']:.1%}.", "",
      "Figures: figures/forest_collision.png, forest_path.png, joint_safety_efficiency.png, pareto_uncertainty.png, "
      "dominance_heatmap.png. Inputs and versions: repro.json. The first run of the script stopped in plotting after "
      "writing its tables; those files were moved to results/_to_delete/phase2_first_run_crashed_in_plotting and are "
      "byte-identical to the final tables (checked with cmp)."]
(P2 / "report.md").write_text("\n".join(L) + "\n")
print("saved", P2 / "report.md")

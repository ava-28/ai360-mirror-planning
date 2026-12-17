# Statistical methodology

[← README](../README.md) · [Method](METHOD.md) · [Results](RESULTS.md) · [Reproducibility](REPRODUCIBILITY.md)

## Pre-specification

The design, methods, hypotheses, α allocation, analysis code and input hashes were frozen on 2026-12-12, before any confirmatory planning. The experiment ran once, with no optional stopping, reruns, exclusions beyond the pre-specified rule, or changes to any test or α allocation.

## Unit of analysis

The scene. Each method's 16 paths are averaged within a scene, and contrasts are paired per scene, since all methods share the scene and the sampler seed. n = 4,000 mirror scenes.

## Hypotheses and decisions

Each hypothesis is one-sided. The **null hypothesis** is that the stated improvement does not hold; "rejected" below means the null hypothesis was rejected.

| Hypothesis | Null hypothesis | log E | p (valid, from E) | Initial level | Final level | Null rejected |
|---|---|---|---|---|---|---|
| **A** (primary): collision, M2A@0.5 vs B3A@0.5 | mean collision difference M2A − B3A ≥ 0 | 22.37 | ≈ 1.9 × 10⁻¹⁰ | 0.020 | 0.020 | yes |
| **B**: clipped (±5 m) path length, M2A@0.5 vs B3A@0.5 | mean clipped path difference M2A − B3A ≥ 0 | 17.51 | ≈ 2.5 × 10⁻⁸ | 0.005 | 0.005 | yes |
| **H2**: collision, M2D@0.05 vs B3D@0.05 | mean collision difference M2D − B3D ≥ 0 | 61.19 | ≈ 2.7 × 10⁻²⁷ | 0 | 0.025 | yes |
| **H3**: interaction I = (M2A − B3A) − (M2D − B3D), collision | I ≤ 0 | 21.42 | ≈ 5.0 × 10⁻¹⁰ | 0 | 0.025 | yes |

log E is the natural logarithm of the e-value. The p-values are rounded to two significant figures (exact frozen values: A 1.9282 × 10⁻¹⁰, B 2.4980 × 10⁻⁸, H2 2.6512 × 10⁻²⁷, H3 4.9875 × 10⁻¹⁰). The decision rule is: reject the null hypothesis iff E ≥ 1 / level, equivalently p = min(1, 1/E) ≤ level.

A and B were rejected at their initial levels; their weight then passed to H2, and from H2 to H3.

## Tests

One-sided exact e-tests for bounded means. The per-scene differences are bounded, and the e-value averages betting martingales with fixed betting fractions 0.25, 0.5 and 0.75 (in the betting framework of Waudby-Smith and Ramdas, 2024). By Markov's inequality, p = min(1, 1/E) is a valid p-value.

## Multiplicity

Graphical procedure (Bretz et al., 2009) controlling the one-sided family-wise error rate at 0.025. Initial weights: A (collision) 0.8 and B (path) 0.2, i.e. levels 0.020 and 0.005. A rejected hypothesis passes its level on along the cycle A → H2 → H3 → B → A.

## Per-hypothesis bounds and tipping points

At each hypothesis's final level, the one-sided bounds reported by the frozen analysis are: collision difference A ≤ −0.64 pp; clipped path difference B ≤ −2.07 cm; collision difference H2 ≤ −2.13 pp. These are per-hypothesis statements, not simultaneous confidence statements.

Tipping points (the number of scenes whose outcome would have to reverse to undo each local test): A 12, B 8, H2 41, H3 13.

## Intervals

The 95% intervals for paired contrasts, in the tables and in `docs/figures/confirm_contrasts.png`, are the frozen analysis's whole-scene bootstrap intervals (10,000 resamples, seed 20270101). They are **descriptive and not multiplicity-adjusted**; decisions use the e-tests only. The per-method and per-stratum intervals in `confirm_methods.png`, `safety_efficiency.png` and `strata.png` are not part of the frozen analysis: they were computed for those figures (whole-scene percentile bootstrap, 10,000 resamples, seed 0) and are descriptive.

## Sensitivity analyses (pre-specified, not decisive)

- Complete-case and favourable-imputation analyses are identical to the primary analysis, because no run failed.
- Sign-flip test for A and H2 collision: p ≈ 1 × 10⁻⁵, which is the resolution floor of 100,000 draws. It is exact only if the scene differences are symmetric.
- Paired t-statistics (asymptotic): A collision t = −7.45; A unclipped path t = −11.4; H2 collision t = −11.1; H2 unclipped path t = −7.76. The unclipped path t-tests concern the ordinary mean and are not confirmatory claims.

## Exact-zero path differences

In 731 of the 4,000 scenes (18.275%) the M2A − B3A per-scene mean path difference is exactly zero at full precision; for M2D − B3D it is 491 scenes (12.275%). These are the `frac_zero` values in the frozen analysis and were recounted independently from the per-scene records.

A per-trajectory table export that rounds path lengths to six decimal places makes more scenes look identical: 1,162 (29.05%) for M2A − B3A and 853 for M2D − B3D. The difference is rounding in the export only; the analysis used full-precision values.

## Path estimand

The confirmatory path claim (B) concerns the mean of per-scene differences clipped to ±5 m. No difference reached the bound in this sample (largest |difference| 2.37 m; 0 clipped), so the clipped and ordinary means coincide at −3.35 cm. This does not establish anything about an unobserved tail.

# Results

[← README](../README.md) · [Method](METHOD.md) · [Statistics](STATISTICS.md) · [Reproducibility](REPRODUCIBILITY.md)

All confirmatory numbers below come from the frozen confirmatory analysis (released as aggregates in [`results/summary_confirmatory/`](../results/summary_confirmatory/SUMMARY.md)). Collision rates, means and the frac-zero counts were also recomputed independently from the per-scene records and match.

## Project status

| Component | Status |
|---|---|
| Dataset v1 (4,000 / 500 / 1,000 / 200 scenes) | Complete; regenerable from `configs/dataset_v1.json` |
| Detector (E1): fine-tuning, 3 seeds, temperature scaling | Complete; results in `results/E1/` |
| Planning sweeps E2-E5 (200 test scenes) | Complete; exploratory |
| Held-out and ablation studies used to design the confirmatory test | Complete; exploratory; results not released |
| **Confirmatory experiment (pre-specified, frozen, run once)** | **Complete (2026-12-12); summary released** |
| Course final report | In progress |
| Further extensions | In progress; not released |

## Confirmatory design

**Dataset v1** (`configs/dataset_v1.json`, public). Randomized rooms, textures, lighting, distractor objects and one mirror per scene (or none), rendered from a fixed elevated camera. Splits use disjoint seed ranges: train 4,000 (seeds 0-3,999), validation 500, test 1,000, and a 200-scene held-out split with unseen colour bands and patterns. The detector and temperature were fitted on train and validation only.

**Confirmatory set.** 10,000 scenes were generated from a separate configuration (seeds 40,000-49,999). Before any planning, a fixed rule selected the analysis population from that pool, in seed order:

| | Scenes |
|---|---|
| Generated pool | 10,000 |
| Mirror scenes skipped because the goal lies inside the mirror footprint (pre-specified) | 150 |
| **Analysis population: first 4,000 eligible mirror scenes** (last seed 48,199) | **4,000** |
| **Mirror-free controls: first 200 mirror-free scenes** | **200** |
| Unused | the remainder |

The configuration and scene metadata for this set are not released yet; their SHA-256 hashes are published so a regenerated copy can be checked.

**Design.** Five methods ran on every scene with the same sampler seed (paired design), 16 paths each, 500 steps, λ = 1, one corruption (Gaussian image noise, std 0.05) and one detector checkpoint (seed 0, T = 0.811). 4,200 scenes × 5 methods = 21,000 method runs; 0 failed, so no imputation was needed.

## Confirmatory results

**Collision rate and mean path length** (4,000 mirror scenes; per-path collision indicators averaged within a scene, then over scenes):

| Method | Collision rate | Mean path (m) | Guidance active |
|---|---|---|---|
| B1 | 32.73% | 4.522 | 0% |
| M2A@0.5 | 10.90% | 4.726 | 97.1% |
| B3A@0.5 | 11.90% | 4.759 | 97.1% |
| M2D@0.05 | 10.57% | 4.726 | 97.6% |
| B3D@0.05 | 13.43% | 4.758 | 97.6% |

**Paired contrasts** (95% whole-scene bootstrap intervals, 10,000 resamples; descriptive and not multiplicity-adjusted):

| Contrast | Difference | 95% CI | Relative | Null hypothesis |
|---|---|---|---|---|
| A: M2A − B3A, collision | −0.995 pp | −1.27 to −0.74 pp | −8.4% | rejected, p ≈ 1.9 × 10⁻¹⁰ |
| B: M2A − B3A, clipped path (±5 m) | −3.35 cm | −3.95 to −2.79 cm | about −0.7% | rejected, p ≈ 2.5 × 10⁻⁸ |
| H2: M2D − B3D, collision | −2.86 pp | −3.37 to −2.37 pp | −21.3% | rejected, p ≈ 2.7 × 10⁻²⁷ |
| H3: interaction (A effect − H2 effect) | +1.86 pp | +1.42 to +2.31 pp | | rejected, p ≈ 5.0 × 10⁻¹⁰ |
| M2D − M2A, collision | −0.33 pp | −0.48 to −0.19 pp | | descriptive |
| B3D − B3A, collision | +1.53 pp | +1.08 to +1.98 pp | | descriptive |

"pp" means percentage points: 11.90% − 10.90% ≈ 1 pp; the relative change divides by the binary rate (1/11.9 ≈ 8.4%). The p-values are the valid e-test p-values, rounded; hypothesis definitions and levels are in [STATISTICS.md](STATISTICS.md).

<img src="figures/confirm_contrasts.png" alt="Paired collision and path-length contrasts with 95% intervals" width="850">

*Paired collision and path-length contrasts with 95% whole-scene bootstrap intervals. The intervals in this figure come from a resampling run separate from the frozen analysis and can differ from the table above in the second decimal. Decisions used the pre-specified e-tests, not these intervals.*

**What the results do not show.** Every guided method takes 20 to 24 cm longer paths than unguided planning, so the path result compares two kinds of guidance, not guidance against none. The H3 interaction mostly reflects binary guidance getting worse under the D configuration (+1.53 pp) rather than probability weighting improving (−0.33 pp); its mechanism is not established.

**Path estimand.** The pre-specified path estimand (B) is the mean of per-scene differences clipped to ±5 m. No per-scene difference reached that bound (largest 2.37 m), so in this sample the clipped and ordinary means coincide at −3.35 cm. That says nothing about an unobserved tail, and the confirmatory claim concerns the clipped estimand only. In 731 of the 4,000 scenes (18.3%) the M2A and B3A path difference is exactly zero; see [STATISTICS.md](STATISTICS.md#exact-zero-path-differences) for why a rounded export shows more.

## Strata (descriptive, not pre-specified)

| Stratum | n | B1 | M2A | B3A | M2D | B3D | M2A − B3A |
|---|---|---|---|---|---|---|---|
| Mirror touching the floor | 2,432 | 32.9% | 6.87% | 8.13% | 6.69% | 10.09% | −1.25 pp |
| Raised mirror | 1,568 | 32.5% | 17.16% | 17.75% | 16.60% | 18.61% | −0.59 pp |

Raised mirrors violate the floor-contact assumption of the projection, and every guided method does much worse on them.

## Mirror-free controls (200 scenes)

Collisions are evaluated only against the true mirror, so mirror-free scenes cannot register a collision (0% for every method by construction). The controls measure false guidance: it activated in 3 of 200 scenes for the A methods and 5 of 200 for the D methods, and the mean path minus B1 was 0.000 m for every method.

## Visual examples

<img src="figures/confirm_gallery_random.png" alt="Eight random confirmatory scenes with sampled paths for B1, B3A and M2A" width="850">

*Eight confirmatory scenes drawn at random (description in the README).*

<img src="figures/gallery_successes.png" alt="Scenes selected because guidance succeeded" width="850">

*Scenes **selected** because guidance succeeded there. This illustrates the mechanism and is not a sample of typical outcomes; compare the random gallery above.*

## Exploratory experiments

These ran before the confirmatory experiment, on dataset v1 scenes, and were used to choose its design. Their statistics are **not adjusted for multiple comparisons** and are exploratory. They are not pooled with the confirmatory results.

- **E1, detector** (`results/E1/e1_table.md`). Fine-tuned SegFormer-B0, 3 seeds: test IoU 0.958-0.960, held-out IoU 0.956-0.958, image AUROC 1.0. Zero-shot ADE20K "mirror" class: IoU 0.0003. Fitted temperatures 0.811-0.852; pixel ECE after scaling 0.0003. The fine-tuned detector is near-perfect on clean in-distribution images, which is why the planning comparisons add image noise.
- **E2, planning baselines** (`results/E2_main/`, 200 test scenes of which 104 have an eligible mirror, clean images, 200 sampler steps). Collisions 31.8% unguided vs 10.6% with probability guidance. Probability guidance was **not distinguishable** from thresholded-mask guidance on clean images: M2 − B3 = −1.0 pp (unadjusted 95% CI −3.1 to +0.1 pp; `results/tables/paired_E2.md`). This run was small, so it neither shows nor rules out an effect of the size later seen in the confirmatory experiment.
- **E3-E5, sweeps** over guidance strength, temperature and sampler steps (`results/E3_guidance/`, `E4_temperature/`, `E5_sampling/`; paired statistics in `results/tables/`). An earlier reading that non-fitted temperatures reduce collisions came from a confounded comparison and was retracted; the corrected matched-scene comparison shows no such effect.
- **Held-out and ablation studies** (code in `experiments/heldout/`, `experiments/U1/`, `experiments/U1_ablation/`). Planning under image corruptions on validation and held-out scenes, used for the power analysis and to choose the confirmatory corruption, thresholds and hypotheses. Their results are not released.

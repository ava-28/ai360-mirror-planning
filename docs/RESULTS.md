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

<img src="figures/confirm_methods.png" alt="Collision rate per method (left) and extra path length relative to unguided planning per guided method (right), with 95% intervals" width="100%">

*Left: collision rate per method. Right: extra path length relative to unguided B1. Points are means over 4,000 scenes; bars are 95% whole-scene percentile bootstrap intervals (10,000 resamples, seed 0). These method-level intervals are not part of the frozen analysis: they were computed for this figure, are descriptive, and are not paired comparisons. Circles: A configuration; squares: D configuration.*

<img src="figures/confirm_contrasts.png" alt="Forest plot of paired per-scene differences: collision contrasts A, H2, H3 and two descriptive contrasts, and the clipped path-length contrasts, each with a 95% interval and, for pre-specified hypotheses, the valid e-test p-value" width="100%">

*Paired per-scene contrasts. Estimates and 95% intervals are copied from the frozen confirmatory analysis (whole-scene bootstrap, 10,000 resamples, seed 20270101); the path contrasts use the clipped ±5 m estimand. Filled markers: pre-specified hypotheses, with their valid e-test p-values; open markers: descriptive. Decisions used the e-tests, not these intervals.*

**What the results do not show.** Every guided method takes 20 to 24 cm longer paths than unguided planning, so the path result compares two kinds of guidance, not guidance against none. The H3 interaction mostly reflects binary guidance getting worse under the D configuration (+1.53 pp) rather than probability weighting improving (−0.33 pp); its mechanism is not established.

**Path estimand.** The pre-specified path estimand (B) is the mean of per-scene differences clipped to ±5 m. No per-scene difference reached that bound (largest 2.37 m), so in this sample the clipped and ordinary means coincide at −3.35 cm. That says nothing about an unobserved tail, and the confirmatory claim concerns the clipped estimand only. In 731 of the 4,000 scenes (18.3%) the M2A and B3A path difference is exactly zero; see [STATISTICS.md](STATISTICS.md#exact-zero-path-differences) for why a rounded export shows more.

## Strata (descriptive, not pre-specified)

| Stratum | n | B1 | M2A | B3A | M2D | B3D | M2A − B3A |
|---|---|---|---|---|---|---|---|
| Mirror touching the floor | 2,432 | 32.9% | 6.87% | 8.13% | 6.69% | 10.09% | −1.25 pp |
| Raised mirror | 1,568 | 32.5% | 17.16% | 17.75% | 16.60% | 18.61% | −0.59 pp |

<img src="figures/strata.png" alt="Collision rate per method for mirrors touching the floor (filled circles) and raised mirrors (open squares), with 95% intervals" width="640">

*Collision rate per method, by whether the mirror touches the floor. Descriptive and not pre-specified; 95% whole-scene bootstrap intervals computed for this figure. Unguided planning (B1) is equally affected in both strata, but every guided method collides 1.8 to 2.5 times as often when the mirror is raised.*

**Why raised mirrors are hard.** The projection assumes that the lowest detected mirror pixel in each image column touches the floor, and back-projects that pixel through the camera onto the floor plane. When the mirror's lower edge is raised, that pixel lies above the floor, so its ray meets the floor plane **behind** the real mirror, further from the camera. The guidance then pushes paths away from the wrong place. The raised mirrors in the [scene galleries](#scene-galleries) show this: there the floor map often lies beyond the true mirror base. In the raised-mirror [selected scene](#selected-scene-examples), every guided path hits the mirror.

## Mirror-free controls (200 scenes)

Collisions are evaluated only against the true mirror, so mirror-free scenes cannot register a collision (0% for every method by construction). The controls measure false guidance: it activated in 3 of 200 scenes for the A methods and 5 of 200 for the D methods, and the mean path minus B1 was 0.000 m for every method.

## From pixels to paths

<img src="figures/perception_to_planning.png" alt="Nine panels for one scene: clean render, noisy detector input, ground-truth mirror mask, detector probability before and after temperature scaling with an identical 0.5 boundary, contact points per image column, projected floor maps with probability and binary values, and the stored planned paths with the true mirror base" width="100%">

*One scene, end to end. Panels tagged "ground truth" are never seen by the planner. Temperature scaling (T = 0.811) sharpens the probabilities but leaves the 0.5 boundary unchanged, so which image columns count and where they land on the floor do not depend on T; only the floor-map values in panel 7 do. In this scene most floor cells have values near 1, so the two maps look alike; 13% of the cells are below 0.9 (lowest 0.51, the lighter cells), and there the probability map repels paths less strongly than the binary map.*

## Diffusion animation

The README animation is drawn by `experiments/visualization/diffusion_animation.py`. It runs the project's own sampler on one stored confirmatory scene and records the state after every reverse-diffusion step. The recording loop repeats the arithmetic and random-number stream of `planning/integration/guided_planner.sample`, which is imported and run unchanged beside it; it changes no scientific code or frozen record.

**Scene selection rule.** Among mirror scenes where the mirror touches the floor and neither B3A nor M2A has a colliding path, the scene where B1 collides most (ties to the lowest position): `confirm_040360`. It shows how guidance acts and is not typical (scene-level collision rates over all 4,000 scenes: B1 32.7%, B3A 11.9%, M2A 10.9%).

**Verification.** The frames shown are real recorded states, spaced by how far the paths still are from their final shape; none is interpolated.

| Method | Final paths equal the unmodified sampler run here | Largest difference from the stored confirmatory paths | Collisions (re-run / stored) |
|---|---|---|---|
| B1 | yes, exactly | 0 (identical) | 16 / 16 |
| B3A | yes, exactly | 10.4 cm (median per path 1.4 cm) | 0 / 0 |
| M2A | yes, exactly | 2.1 cm (median per path 0.5 cm) | 0 / 0 |

The stored confirmatory run used macOS (arm64); this re-run used Linux (arm64), both with NumPy 2.2.6. Unguided sampling is bit-identical across the two machines, but guided sampling is not: floating-point differences in the guidance computation grow over 500 steps. On 20 randomly drawn scenes, the guided paths were bit-identical in 14 (B3A) and 15 (M2A) scenes; in the others individual paths moved by up to 3.5 m (a path switching sides of the mirror), while the number of colliding paths was identical in all 20 scenes for every method. Exact reproduction of guided paths therefore requires the original machine; the confirmatory numbers come from the stored run.

<img src="figures/diffusion_planner_static.png" alt="Grid of recorded sampler states: rows B1, B3A, M2A; columns initial noise, two intermediate steps and the final paths with collision counts" width="100%">

*Static version of the animation: four recorded states per method (initial noise, two intermediate steps, final paths). Crosses mark where colliding paths come closest to the mirror. Video version: [diffusion_planner.mp4](media/diffusion_planner.mp4).*

## Selected scene examples

<img src="figures/trajectory_examples.png" alt="Four selected scenes with noisy detector input and floor view" width="100%">

The four scenes in the README are chosen by fixed rules, applied to the stored per-scene collision counts (ties to the lowest position), the same rules as in `experiments/confirm_trajectories.py`:

1. **Both guided methods succeed:** mirror on the floor; B3A and M2A have no colliding path; B1 collides most (`confirm_040360`: B1 16, B3A 0, M2A 0 of 16).
2. **Probability guidance better:** mirror on the floor; largest B3A − M2A collision count (`confirm_043144`: 8, 16, 0).
3. **Binary guidance better:** mirror on the floor; largest M2A − B3A collision count (`confirm_045371`: 15, 1, 16).
4. **Raised mirror, both fail:** among raised mirrors where B3A and M2A together hit at least 28 of 32 times, the one where M2A's paths moved furthest from B1's (`confirm_041859`, raised 15 cm: 9, 16, 16).

Examples 2 and 3 are the most extreme scenes in each direction, not typical ones.

## Scene galleries

<img src="figures/confirm_gallery_random.png" alt="Eight randomly drawn confirmatory scenes, each with the noisy detector input and a floor view with stored paths" width="100%">

*Eight scenes **drawn at random** (seed 2026) from the 4,000, with no condition on the outcome. Top of each pair: the detector's actual noisy input with the predicted mirror outline (p = 0.5). Bottom: floor map built from the detector (purple), true mirror base (black), and the 16 stored paths per method with the number that hit the mirror. Random scenes include failures: in one, every method collides in all 16 paths.*

<img src="figures/gallery_successes.png" alt="Eight confirmatory scenes selected because unguided planning collided often and probability guidance did not" width="100%">

*Eight **selected** scenes, drawn at random (same seed) from the 765 of 4,000 where B1 hits in at least 8 of 16 paths and M2A in none. They illustrate the mechanism and are not a sample of typical outcomes.*

An earlier version of these galleries drew the detector's probabilities (computed from the noisy input) over the clean render, while its caption described the background as the noisy input. The galleries now show the noisy input that the detector actually received.

## Detector results (exploratory)

The detector was trained and evaluated (experiment E1) before, and separately from, the confirmatory planning experiment, on dataset v1 (clean images). These results are exploratory; the confirmatory experiment uses only the seed-0 checkpoint and adds image noise.

<img src="../results/E1/figures/training_curves.png" alt="Training and validation loss and validation IoU over 20 epochs for three fine-tuning seeds" width="100%">

*Fine-tuning SegFormer-B0 for 20 epochs, three seeds: per-pixel cross-entropy (left, log scale) and validation IoU at threshold 0.5 (right).*

<img src="../results/E1/figures/reliability_test.png" alt="Reliability diagrams on the test split for the zero-shot detector and three fine-tuned seeds, per pixel and per image column, before and after temperature scaling" width="100%">

*Reliability diagrams on the test split (rows: zero-shot ADE20K model and fine-tuned seeds 0-2; columns: per pixel and per image column, before and after temperature scaling). Bars on the diagonal are perfectly calibrated. Summary metrics are in `results/E1/e1_table.md`.*

## Exploratory experiments

These ran before the confirmatory experiment, on dataset v1 scenes, and were used to choose its design. Their statistics are **not adjusted for multiple comparisons** and are exploratory. They are not pooled with the confirmatory results.

- **E1, detector** (`results/E1/e1_table.md`). Fine-tuned SegFormer-B0, 3 seeds: test IoU 0.958-0.960, held-out IoU 0.956-0.958, image AUROC 1.0. Zero-shot ADE20K "mirror" class: IoU 0.0003. Fitted temperatures 0.811-0.852; pixel ECE after scaling 0.0003. The fine-tuned detector is near-perfect on clean in-distribution images, which is why the planning comparisons add image noise.
- **E2, planning baselines** (`results/E2_main/`, 200 test scenes of which 104 have an eligible mirror, clean images, 200 sampler steps). Collisions 31.8% unguided vs 10.6% with probability guidance. Probability guidance was **not distinguishable** from thresholded-mask guidance on clean images: M2 − B3 = −1.0 pp (unadjusted 95% CI −3.1 to +0.1 pp; `results/tables/paired_E2.md`). This run was small, so it neither shows nor rules out an effect of the size later seen in the confirmatory experiment.
- **E3-E5, sweeps** over guidance strength, temperature and sampler steps (`results/E3_guidance/`, `E4_temperature/`, `E5_sampling/`; paired statistics in `results/tables/`). An earlier reading that non-fitted temperatures reduce collisions came from a confounded comparison and was retracted; the corrected matched-scene comparison shows no such effect.
- **Held-out and ablation studies** (code in `experiments/heldout/`, `experiments/U1/`, `experiments/U1_ablation/`). Planning under image corruptions on validation and held-out scenes, used for the power analysis and to choose the confirmatory corruption, thresholds and hypotheses. Their results are not released.

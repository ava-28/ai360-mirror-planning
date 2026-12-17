# Calibrated Mirror Perception as Guidance for Diffusion Path Planning

**AI 360 (Deep Learning), University of British Columbia** · Ava Ahmadi (individual project) · Instructors: Prof. Leonid Sigal, Prof. Evan Shelhamer

Mirrors are a known failure case for camera-based navigation. An RGB camera sees the reflected room, so a mirror can look like open floor. This project asks whether a diffusion path planner avoids mirrors better when it is guided by a detector's **calibrated per-pixel mirror probabilities** than when it is guided by a **thresholded (binary) mirror mask**, with the same detector, the same floor geometry and the same guidance strength.

**What I built.** A complete pipeline in simulation: a MuJoCo generator for randomized mirror scenes; a SegFormer-B0 mirror detector fine-tuned and temperature-calibrated on those scenes; a projection of the detector's output onto a floor occupancy map; and a score-based diffusion sampler over 2D paths whose reverse process is steered by a collision-avoidance term computed from that map.

**What the confirmatory experiment showed.** On 4,000 new mirror scenes (noise level 0.05, nominal guidance strength λ = 1), probability-weighted guidance (M2A) collided in **10.90%** of sampled paths versus **11.90%** for binary-mask guidance (B3A). That is an **absolute reduction of 0.995 percentage points** (95% CI 0.74 to 1.27 pp), or a **relative reduction of about 8.4%**. Its paths were also **3.35 cm shorter** on average (95% CI 2.79 to 3.95 cm) on a mean length of about 4.7 m. Both effects were pre-specified hypotheses and both were rejected under a multiplicity-controlled test. They are statistically clear but practically small; see [Limitations](#14-limitations).

<img src="docs/figures/confirm_methods.png" alt="Collision rate and extra path length for each method in the confirmatory experiment" width="850">

*Left: collision rate per method with 95% scene-bootstrap intervals. Right: extra path length relative to unguided planning. 4,000 confirmatory scenes, noise 0.05, λ = 1.*

---

## Contents

- [Project status](#3-current-project-status)
- [Main findings](#4-main-findings-and-verified-quantitative-results)
- [Visual demonstration](#5-visual-demonstration)
- [Research question](#6-research-question)
- [Mathematical formulation](#7-mathematical-formulation)
- [Pipeline](#8-system-architecture-and-pipeline)
- [Data and experimental design](#9-dataset-and-experimental-design)
- [Methods and baselines](#10-methods-and-baselines)
- [Confirmatory results](#11-confirmatory-results)
- [Exploratory experiments](#12-exploratory-experiments-and-ablations)
- [Statistical methodology](#13-statistical-methodology)
- [Limitations](#14-limitations)
- [Installation and reproducibility](#15-installation-and-reproducibility)
- [Repository structure](#16-repository-structure)
- [References](#17-references-and-acknowledgements)

## 2. Summary

| | |
|---|---|
| Problem | Planning collision-free paths when the obstacle (a mirror) is only visible through an uncertain image detector |
| Perception | SegFormer-B0 (ADE20K-pretrained) fine-tuned on 4,000 rendered scenes; temperature scaling fitted on validation |
| Planner | Score-based diffusion (VP-SDE) over 64-waypoint paths with an analytic Gaussian-mixture prior; no learned denoiser |
| Guidance | Gradient of a weighted log-survival cost over a floor occupancy map, applied at the Tweedie estimate of the clean path |
| Main comparison | Probability-weighted map (M2A) vs binary map (B3A), identical support, geometry and λ |
| Evaluation | Exact continuous segment-to-segment clearance; 16 paths per scene; paired over scenes |
| Scope | Simulation only (MuJoCo), RGB only, one fixed camera, one detector checkpoint |

## 3. Current project status

| Component | Status |
|---|---|
| Dataset v1 (4,000 / 500 / 1,000 / 200 scenes) | Complete; regenerable from `configs/dataset_v1.json` |
| Detector (E1): fine-tuning, 3 seeds, temperature scaling | Complete; results in `results/E1/` |
| Planning sweeps E2-E5 (200 test scenes) | Complete; exploratory |
| Held-out and ablation studies used to design the confirmatory test | Complete; exploratory; results not released |
| **Confirmatory experiment (pre-specified, frozen, run once)** | **Complete (2026-12-12); summary released in `results/summary_confirmatory/`** |
| Course final report | In progress |
| Further extensions | In progress; not released |

The confirmatory experiment is finished. The project as a whole is not: the final report is in progress, and the conclusions are limited to the setting described below.

## 4. Main findings and verified quantitative results

All numbers in this section come from the confirmatory analysis (`results/summary_confirmatory/SUMMARY.md`), which was produced once from a frozen protocol. I recomputed the collision rates, paired differences, bootstrap intervals and path differences independently from the per-trajectory output before writing this README; they match.

| Finding | Estimate | 95% CI (scene bootstrap) | Pre-specified test |
|---|---|---|---|
| Unguided planning (B1) collision rate | 32.73% | | descriptive |
| M2A vs B3A, collision (absolute) | **−0.995 pp** (10.90% vs 11.90%) | −1.27 to −0.74 pp | A: rejected, p ≤ 1.9 × 10⁻¹⁰ |
| M2A vs B3A, collision (relative) | **−8.4%** | | |
| M2A vs B3A, clipped path length | **−3.35 cm** | −3.95 to −2.79 cm | B: rejected, p ≤ 2.5 × 10⁻⁸ |
| M2D vs B3D, collision (absolute) | −2.86 pp (10.57% vs 13.43%) | −3.37 to −2.37 pp | H2: rejected |
| Interaction (A effect minus H2 effect) | +1.86 pp | +1.42 to +2.31 pp | H3: rejected |
| Mirror-free controls (200 scenes) | 0% collisions, no detour for any method | | descriptive |

**How to read these.** "pp" means percentage points: 11.90% minus 10.90% is about 1 pp. The relative reduction divides that by the binary rate: 1/11.9 ≈ 8.4%. Both describe the same effect.

**What the results do not show.** Every guided method takes 20-24 cm longer paths than unguided planning, so the efficiency result compares two kinds of guidance, not guidance against no guidance. The H3 interaction is mostly explained by binary guidance getting worse under the D configuration (+1.53 pp), not by probability weighting improving (−0.33 pp); its mechanism is not established.

## 5. Visual demonstration

**Eight confirmatory scenes drawn at random**, with no condition on the outcome. Top: the detector's mirror probability over the input image. Bottom: the 16 sampled paths per method (grey: unguided B1; black: binary B3A; blue: probability-weighted M2A), the projected floor map (blue dots) and the true mirror base (orange). The number of colliding paths out of 16 is printed above each map.

<img src="docs/figures/confirm_gallery_random.png" alt="Eight random confirmatory scenes with sampled paths for B1, B3A and M2A" width="850">

Random scenes include failures: in one scene every method collides in all 16 paths. For contrast, `docs/figures/gallery_successes.png` shows scenes **selected** because guidance succeeded there; it illustrates the mechanism and is not a sample of typical outcomes.

**Paired contrasts.** Collision and path-length differences with 95% scene-bootstrap intervals. Decisions used the pre-specified e-tests (Section 13), not these intervals.

<img src="docs/figures/confirm_contrasts.png" alt="Paired collision and path-length contrasts with 95% intervals" width="850">

## 6. Research question

When perception enters a diffusion planner as a log-probability of safety, does keeping the detector's calibrated probabilities (rather than thresholding them into a mask) give fewer collisions and shorter paths at the same nominal guidance strength?

The submitted course proposal ("Calibrated Mirror Perception as Guidance for Diffusion Path Planning") posed a broader set of questions about calibration, guidance strength and sampler discretization. The confirmatory experiment tests the narrower question above; the broader sweeps are exploratory (Section 12).

## 7. Mathematical formulation

**Paths.** A path is τ ∈ ℝ^{H×2} with H = 64 floor waypoints. The start and goal are fixed, so diffusion runs on the interior z ∈ ℝ^D, D = 2(H − 2).

**Prior.** A Gaussian mixture over five smooth path templates (lateral detours of −1.2 to +1.2 m) with a shared covariance Σ = K ⊗ I₂, where K is a squared-exponential kernel damped to zero at the endpoints:

p₀(z) = Σₘ πₘ 𝒩(z; μₘ, Σ).

**Forward process.** Variance-preserving SDE (Song et al., 2021), dx = −½β(t)x dt + √β(t) dW, with β linear from 0.1 to 20. Its marginal is again a Gaussian mixture, pₜ(x) = Σₘ πₘ 𝒩(x; aμₘ, a²Σ + (1 − a²)I), so the score ∇ log pₜ is **computed exactly**; nothing is learned. This isolates the effect of the guidance term from score-network error.

**Perception to floor map.** The detector gives logits l_{vu} per image row v and column u. A column is *supported* if maxᵥ l_{vu} exceeds a logit level set by a support threshold πₛ at the fitted temperature T. Its contact row (the lowest row above that level) is back-projected through the known camera onto a 2 cm floor grid, then dilated by the 15 cm robot radius. Each supported cell gets a value p_c:

- probability-weighted (M2): p_c = σ(maxᵥ l_{vu} / T), the temperature-calibrated column probability;
- binary (B3): p_c = 1 − 10⁻³ on every supported cell.

The support (which cells count, and where they land) depends only on the logits and πₛ, so M2 and B3 differ **only** in the values p_c.

**Guidance cost.** For a path τ,

g(τ) = Σ_c w_c(τ) log(1 − p_c),  w_c(τ) = sigmoid((r − minₕ ‖xₕ − c‖) / ε),

with r = 5 cm and ε = 2 cm. Cells near the path contribute log(1 − p_c) ≤ 0, so g is higher for paths that keep away from likely mirror cells. Because one image column is dilated into many neighbouring cells that describe the same event, g is a **surrogate cost**, not an exact log-probability of a collision-free path, and λ = 1 has no Bayesian interpretation.

**Guided reverse process.** Guidance is applied at the Tweedie estimate of the clean path, τ̂₀(x) = E[x₀ | xₜ = x], with the exact Jacobian:

ŝₜ(x) = ∇ log pₜ(x) + λ J(x)ᵀ ∇_τ g(τ̂₀(x)).

Sampling uses reverse-time Euler-Maruyama with 500 steps.

**Evaluation.** A path collides if the exact minimum distance between its polyline and the true mirror segment is below the robot radius (15 cm). The smooth cost above is never used for evaluation.

## 8. System architecture and pipeline

```text
MuJoCo scene (seeded)          environment/scenes/generate_dataset.py
   │ render RGB 256×256, add Gaussian noise (std 0.05)     perception/corruptions.py
   ▼
SegFormer-B0 logits            perception/models/segformer.py  (fine-tuned, seed 0)
   │ temperature T = 0.811 (fitted on validation)          calibration/
   ▼
Column support + contact row   geometry/projection/floor_projection.py
   │ back-project through the camera, dilate by robot radius  geometry/projection/camera.py
   ▼
Floor map p_c (2 cm grid)      M2: calibrated probabilities · B3: binary
   │
   ▼
Log-survival guidance          guidance/method_2_pixel_uncertainty/log_survival.py
   │ gradient applied at the Tweedie estimate
   ▼
Guided reverse VP-SDE          planning/integration/guided_planner.py, trajectory_planner/
   │ 16 paths per scene, 500 steps
   ▼
Exact clearance, path length   trajectory_planner/guidance.py (min_clearance)
```

## 9. Dataset and experimental design

**Dataset v1** (`configs/dataset_v1.json`, public). Randomized rooms, textures, lighting, distractor objects and one mirror per scene (or none), rendered from a fixed elevated camera. Splits use disjoint seed ranges: train 4,000 (seeds 0-3,999), validation 500, test 1,000, and a 200-scene held-out split with unseen colour bands and patterns. The detector and temperature were fitted on train and validation only.

**Confirmatory set.** 10,000 scenes were generated from a separate configuration (seeds 40,000-49,999). Before any planning, a fixed rule selected the analysis population from that pool, in seed order:

| | Scenes |
|---|---|
| Generated pool | 10,000 |
| Mirror scenes skipped because the goal lies inside the mirror footprint | 150 |
| **Analysis population: first 4,000 eligible mirror scenes** (last seed 48,199) | **4,000** |
| **Mirror-free controls: first 200 mirror-free scenes** | **200** |
| Unused | the remainder |

This reconciles the "10,000-scene confirmatory set" mentioned in earlier versions of this README with the 4,000 + 200 scenes analysed. The configuration and scene metadata for this set are not released yet (Section 15); the SHA-256 of the metadata is published so a regenerated copy can be checked.

**Design.** Five methods were run on every scene with the same sampler seed (paired design), 16 paths each, 500 steps, λ = 1, one corruption (Gaussian noise, std 0.05) and one detector checkpoint. 4,200 scenes × 5 methods = 21,000 method runs; 0 failed.

## 10. Methods and baselines

| Method | Map values | Support threshold πₛ | Role |
|---|---|---|---|
| **B1** | none (no guidance) | | unguided reference |
| **B3A@0.5** | binary | 0.5 | binary-mask baseline |
| **M2A@0.5** | calibrated probability | 0.5 | probability-weighted guidance |
| **B3D@0.05** | binary | 0.05, decoupled | binary baseline with a wider support |
| **M2D@0.05** | calibrated probability | 0.05, decoupled | probability-weighted, wider support |

**A vs D configurations.** Lowering the support threshold adds columns but also moves every contact row toward the camera, which confounds "more support" with "different geometry". The D (decoupled) configuration counts columns at πₛ = 0.05 but places each column at its 0.5 contact row where one exists, and otherwise reads the row from a Theil-Sen line fitted to the mirror's bottom edge. A-to-D comparisons are therefore not pure threshold comparisons.

Earlier exploratory baselines (B0 exact mirror position, B2 ground-truth mask, M1 linear soft cost, zero-shot detector) are reported in `results/E2_main/` and `results/E2_oracle/`.

## 11. Confirmatory results

**Collision rate and mean path length** (4,000 mirror scenes; per-path collision averaged within a scene, then over scenes):

| Method | Collision rate | Mean path (m) | Guidance active |
|---|---|---|---|
| B1 | 32.73% | 4.522 | 0% |
| M2A@0.5 | 10.90% | 4.726 | 97.1% |
| B3A@0.5 | 11.90% | 4.759 | 97.1% |
| M2D@0.05 | 10.57% | 4.726 | 97.6% |
| B3D@0.05 | 13.43% | 4.758 | 97.6% |

**Path length.** The pre-specified path estimand (B) is the mean of per-scene differences clipped to ±5 m. No per-scene difference exceeded 5 m (largest 2.37 m), so in this sample the clipped and ordinary means coincide at −3.35 cm. That says nothing about an unobserved tail, and the confirmatory claim is about the clipped estimand only.

**Strata (descriptive, not pre-specified).**

| Stratum | n | B1 | M2A | B3A | M2A − B3A |
|---|---|---|---|---|---|
| Mirror touching the floor | 2,432 | 32.9% | 6.87% | 8.13% | −1.25 pp |
| Raised mirror | 1,568 | 32.5% | 17.16% | 17.75% | −0.59 pp |

Raised mirrors violate the floor-contact assumption of the projection, and all guided methods do much worse on them.

**Mirror-free controls.** 0% collisions for every method. False guidance activations in 3 of 200 scenes (A) and 5 of 200 (D), with no measurable detour.

**Failures and exclusions.** 0 failed runs; no imputation. The only exclusion is the pre-specified one (goal inside the mirror footprint, 150 scenes), applied from metadata before planning.

Full tables, decision levels, sensitivity analyses and integrity hashes: [`results/summary_confirmatory/SUMMARY.md`](results/summary_confirmatory/SUMMARY.md).

## 12. Exploratory experiments and ablations

These ran before the confirmatory experiment, on dataset v1 scenes, and were used to choose its design. Their statistics are **not adjusted for multiple comparisons** and should be read as exploratory. They are not pooled with the confirmatory results.

- **E1, detector** (`results/E1/e1_table.md`). Fine-tuned SegFormer-B0, 3 seeds: test IoU 0.958-0.960, held-out IoU 0.956-0.958, image AUROC 1.0. Zero-shot ADE20K "mirror" class: IoU 0.0003. Fitted temperatures 0.811-0.852; pixel ECE after scaling 0.0003. The fine-tuned detector is near-perfect on clean in-distribution images, which is why the planning comparisons add image noise.
- **E2, planning baselines** (`results/E2_main/`, 200 test scenes, clean images). Collision 31.8% unguided vs 10.6% with probability guidance; probability guidance was **not distinguishable** from thresholded-mask guidance (B2, B3) on clean images.
- **E3-E5, sweeps** over guidance strength, temperature and sampler steps (`results/E3_guidance/`, `E4_temperature/`, `E5_sampling/`, paired statistics in `results/tables/`). An earlier reading that non-fitted temperatures reduce collisions came from a confounded comparison and was retracted; the corrected matched-scene comparison shows no such effect.
- **Held-out and ablation studies** (code in `experiments/heldout/`, `experiments/U1/`, `experiments/U1_ablation/`). Planning under image corruptions on validation and held-out scenes, used for power analysis and to choose the confirmatory corruption, thresholds and hypotheses. Their results are not released.

## 13. Statistical methodology

- **Unit of analysis.** The scene. Each method's 16 paths are averaged within a scene; contrasts are paired per scene, since all methods share the scene and sampler seed.
- **Pre-specification.** The design, methods, hypotheses, α allocation, analysis code and input hashes were frozen before any confirmatory planning, and the experiment ran once with no optional stopping, reruns or changes.
- **Tests.** One-sided exact e-tests for bounded means: per-scene differences are bounded, and the e-value averages betting martingales with fixed betting fractions 0.25, 0.5 and 0.75 (in the betting framework of Waudby-Smith and Ramdas, 2024). Valid p-values are p = min(1, 1/E) by Markov's inequality.
- **Multiplicity.** Graphical procedure (Bretz et al., 2009) controlling the one-sided family-wise error rate at 0.025. Initial weights: A (collision) 0.8, B (path) 0.2; rejected hypotheses pass their level on in the order A → H2 → H3 → B → A. All four were rejected at their available levels.
- **Intervals.** 95% whole-scene bootstrap intervals are **descriptive and not multiplicity-adjusted**. One-sided bounds at each hypothesis's final level are per-hypothesis, not simultaneous.
- **Sensitivity.** Complete-case and favourable-imputation analyses (identical, since no runs failed); sign-flip and paired t-tests agree in direction. Tipping points (scenes whose reversal would undo each local test): A 12, B 8, H2 41, H3 13.

## 14. Limitations

- **Simulation only.** Synthetic MuJoCo scenes from one generator; no real images and no physical robot. Nothing here establishes transfer to real environments.
- **One detector checkpoint** (seed 0 of three). Conclusions concern this checkpoint, not the training procedure.
- **One corruption** (Gaussian noise, std 0.05). The fine-tuned detector is near-perfect on clean images, where E2 found no difference between probability and binary guidance.
- **Matched nominal λ = 1** does not equalize effective guidance strength between the two map types, and it is not a validation-selected operating point for either method.
- **Small practical effects.** About 1 pp of collisions and about 3 cm (0.7%) of path length.
- **Floor-contact assumption.** Raised mirrors violate it and remain much harder (17% collisions).
- **Planner.** The analytic Gaussian-mixture prior over five templates keeps the score exact but is far simpler than a learned trajectory model.
- **Path estimand.** The confirmatory path claim concerns the mean of clipped per-scene differences.

## 15. Installation and reproducibility

**Environments.** Python 3.12.0, two pinned `pip freeze` locks:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt                       # planning, rendering, detector (torch, mujoco, transformers)
python3.12 -m venv .venv-analysis
.venv-analysis/bin/pip install -r environment/analysis/requirements-analysis.lock.txt   # statistics, tests (scipy, pandas, pytest)
```

**Tests** (67 tests; no data, GPU or checkpoints needed):

```bash
python -m trajectory_planner.tests.run_tests                    # 17 planner tests (NumPy only)
python tests/test_calibration.py && python tests/test_projection_guidance.py && python tests/test_projection_support.py
python -m pytest experiments/confirm/test_launcher.py experiments/heldout/test_phase3_lib.py   # 41 statistics and launcher tests
```

`experiments/confirm/test_core.py` and `test_e2e_confirm.py` check equivalence against stored private runs and do not run from a fresh clone.

**Exploratory pipeline (fully public).**

```bash
python scripts/validate_dataset.py
bash scripts/overnight_e1.sh            # E1: fine-tuning (3 seeds), temperature scaling, evaluation
bash scripts/overnight_planning.sh      # E2-E5 planning runs (CPU)
python -m experiments.collect_planning  # summary tables and figures
python -m experiments.paired_stats      # paired scene-clustered bootstrap
```

**Seeds.** Dataset scenes are seeded by split (Section 9). Image noise and the sampler are seeded by a scene's position in the frozen scene list, so results do not depend on worker count or execution order. Detector fine-tuning uses seeds 0, 1, 2; planning uses seed 0.

**What is and is not reproducible from this repository.**

| Artifact | Public | Notes |
|---|---|---|
| Dataset v1 generator, configuration, split files | yes | regenerate and compare with `data/metadata/` |
| Detector training and calibration code | yes | weights are not committed; retrain with `scripts/overnight_e1.sh` |
| Planner, projection, guidance, confirmatory pipeline code | yes | `experiments/confirm/` |
| E1-E5 summary tables and figures | yes | `results/` |
| Confirmatory summary tables and figures | yes | `results/summary_confirmatory/`, `docs/figures/confirm_*.png` |
| Confirmatory configuration, scene metadata, frozen inputs and logits | **no** | held back until the project is final; SHA-256 hashes published |
| Per-trajectory confirmatory outputs | **no** | as above |
| Detector checkpoint | **no** | large; checkpoint file hashes recorded in the frozen design |

The confirmatory numbers therefore **cannot yet be reproduced end to end from public files alone**: the analysis code is public, but its frozen inputs are not. The released summary records the SHA-256 of every private artifact so they can be verified when released.

## 16. Repository structure

```text
├── README.md, JOURNAL.md, PROJECT_GUIDELINES.md, requirements.txt
├── environment/          MuJoCo scene generator, rendering, dependency locks
├── configs/              dataset configuration
├── data/                 tracked metadata and split files (images and masks are regenerated)
├── perception/           SegFormer model, dataset, corruptions, training, inference
├── calibration/          temperature scaling; ECE, NLL, Brier
├── geometry/projection/  camera model; floor projection (original, supported and decoupled maps)
├── guidance/             log-survival guidance (method 2)
├── trajectory_planner/   analytic GMM prior, VP-SDE, exact score, Tweedie, sampler, tests
├── planning/integration/ guided reverse sampler connecting perception to the planner
├── experiments/          E1, E2-E5, held-out, ablation and confirmatory pipelines
├── scripts/              entry points (dataset validation, overnight runs, Colab packing)
├── tests/                calibration and projection tests
├── results/              E1-E5 tables and figures; confirmatory summary
└── docs/figures/         README figures
```

## 17. References and acknowledgements

- Song, Sohl-Dickstein, Kingma, Kumar, Ermon, Poole (2021). Score-based generative modeling through stochastic differential equations. ICLR.
- Chung, Kim, McCann, Klasky, Ye (2023). Diffusion posterior sampling for general noisy inverse problems. ICLR.
- Janner, Du, Tenenbaum, Levine (2022). Planning with diffusion for flexible behavior synthesis. ICML.
- Xie et al. (2021). SegFormer: simple and efficient design for semantic segmentation with transformers. NeurIPS.
- Guo, Pleiss, Sun, Weinberger (2017). On calibration of modern neural networks. ICML.
- Yang et al. (2019). Where is my mirror? ICCV.
- Todorov, Erez, Tassa (2012). MuJoCo: a physics engine for model-based control. IROS.
- Bretz, Maurer, Brannath, Posch (2009). A graphical approach to sequentially rejective multiple test procedures. Statistics in Medicine.
- Waudby-Smith, Ramdas (2024). Estimating means of bounded random variables by betting. JRSS-B.

**Relationship to MATH 448.** This repository does not depend on the MATH 448 repository. The diffusion planner here is an independent implementation (`trajectory_planner/`; see its README for the relationship and the AI-use disclosure). The course proposal described reusing the MATH 448 group project's sampler; that project is credited where its ideas are referenced.

The guidance-at-the-Tweedie-estimate construction, temperature scaling and the calibration metrics are established methods and are not claimed as new. Implementation was AI-assisted and disclosed per course policy (see `JOURNAL.md`). Thanks to Prof. Leonid Sigal and Prof. Evan Shelhamer.

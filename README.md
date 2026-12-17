# Calibrated Mirror Perception as Guidance for Diffusion Path Planning

**AI 360 (Deep Learning), University of British Columbia** · Ava Ahmadi (individual project) · Instructors: Prof. Leonid Sigal, Prof. Evan Shelhamer

[![tests](https://github.com/ava-28/ai360-mirror-planning/actions/workflows/tests.yml/badge.svg)](https://github.com/ava-28/ai360-mirror-planning/actions/workflows/tests.yml)

Mirrors are a known failure case for camera-based navigation: an RGB camera sees the reflected room, so a mirror can look like open floor. This project feeds a mirror detector's output into a diffusion path planner in simulation and tests, in a pre-specified experiment, whether keeping the detector's calibrated probabilities is better than thresholding them.

<img src="docs/media/diffusion_planner.gif" alt="Animation of 16 sampled paths per method being denoised from random noise into smooth paths: unguided paths (grey) end with every path hitting the mirror; binary-guided (orange) and probability-guided (blue) paths bend around the detected mirror and none hit it" width="100%">

*The project's own sampler on a real confirmatory scene: 16 paths per method start from **identical** random noise and are denoised over 500 reverse-diffusion steps. Unguided paths (B1) all hit the mirror; paths guided by the binary (B3A) or calibrated-probability (M2A) floor map avoid it. Every frame is a recorded sampler state, not an interpolation. The scene was selected by a fixed rule (mirror on the floor; neither guided method collides; B1 collides most) to show the mechanism and is **not typical**: over 4,000 scenes the collision rates are 32.7%, 11.9% and 10.9%. Static version and verification: [docs/RESULTS.md](docs/RESULTS.md#diffusion-animation).*

## Research question

When a mirror detector guides a diffusion path planner, does keeping the detector's **calibrated per-pixel probabilities** give fewer collisions and shorter paths than guiding with a **thresholded (binary) mask**, when the detector, the floor geometry and the nominal guidance strength are the same?

## Main findings

Confirmatory experiment, run once from a frozen protocol on 4,000 new simulated mirror scenes (image noise std 0.05, nominal guidance strength λ = 1, 16 sampled paths per scene, 500 sampler steps):

| | Binary guidance (B3A) | Probability guidance (M2A) | Difference, M2A − B3A (95% CI) |
|---|---|---|---|
| Collision rate | 11.90% | 10.90% | **−0.995 percentage points** (−1.27 to −0.74), **8.4% relative** |
| Path length, clipped estimand\* | 4.759 m | 4.726 m | **−3.35 cm** (−3.95 to −2.79) |

Unguided planning (B1), for scale: 32.73% collisions, mean path 4.522 m.

\* The pre-specified path estimand is the mean of per-scene path differences **clipped to ±5 m**. No difference reached that bound in this sample (largest 2.37 m), so the ordinary mean difference is also −3.35 cm, but the confirmatory claim concerns the clipped mean only.

- The **null hypotheses** of no collision reduction (A) and of no reduction in clipped path length (B) were both **rejected** at a one-sided family-wise error rate of 0.025 (exact e-tests with graphical multiplicity control; p ≈ 1.9 × 10⁻¹⁰ for A and p ≈ 2.5 × 10⁻⁸ for B). The secondary null hypotheses H2 and H3 were also rejected ([docs/STATISTICS.md](docs/STATISTICS.md)).
- The effects are **statistically clear but practically small**: about 1 percentage point of collisions, and about 3 cm on paths of about 4.7 m (0.7%).
- Every guided method takes 20 to 24 cm longer paths than unguided planning, so the path result compares two kinds of guidance, not guidance against none.
- On clean images, an earlier, smaller exploratory run (E2, 104 mirror scenes) estimated a similar difference (−1.0 pp) but with an interval that included zero (−3.1 to +0.1 pp). The confirmatory test covers one image-noise level only.
- The intervals are descriptive whole-scene bootstrap intervals; decisions used the pre-specified e-tests.

<img src="docs/figures/trajectory_examples.png" alt="Four selected scenes, each shown as the noisy detector input with the predicted mirror outline above a top-down floor view with the floor map, true mirror base and 16 stored paths per method: one where both guided methods succeed, one where probability guidance is better, one where binary guidance is better, and one raised mirror where both fail" width="100%">

*Four **selected** scenes, one per outcome, chosen by fixed rules including counterexamples ([rules](docs/RESULTS.md#selected-scene-examples)). Top: the detector's actual noisy input, with the predicted mirror outline (p = 0.5). Bottom: floor map built from the detector (purple), true mirror base (black; used only to score collisions), and the 16 stored paths per method, with the number that hit the mirror. In the last scene the mirror is raised 15 cm, which breaks the floor-contact assumption, and both guided methods fail.*

Full tables, strata, controls, random scenes and exploratory experiments: [docs/RESULTS.md](docs/RESULTS.md).

## Architecture

<img src="docs/figures/architecture.png" alt="Pipeline diagram with real thumbnails from one scene. Top row: procedural MuJoCo scene, noisy RGB camera image, SegFormer-B0 mirror detector, temperature scaling, support and contact rows, back-projection with dilation onto a floor grid. Bottom row: binary or probability floor-map values, log-survival guidance at the Tweedie estimate, guided reverse diffusion, sampled trajectories, collision evaluation, and a separate dashed ground-truth box that feeds only the evaluation" width="100%">

*Stages are coloured by role. Every thumbnail is a real intermediate output from the animated scene. The planner sees only the noisy image and what is computed from it; the clean render and the true mirror geometry (dashed) are used only to generate the scene and to score collisions. Editable vector version: [architecture.svg](docs/figures/architecture.svg).*

The planner's prior is an analytic Gaussian mixture over five smooth path templates, so the diffusion score is computed exactly rather than learned; this isolates the guidance term from score-network error. The sampler is NumPy and runs on the CPU; detector training and inference use PyTorch on CUDA, Apple MPS or the CPU. Formulation and module map: [docs/METHOD.md](docs/METHOD.md).

| Method | Floor-map values | Role |
|---|---|---|
| B1 | none (no guidance) | unguided reference |
| B3A@0.5 | binary, support threshold 0.5 | binary-mask baseline |
| **M2A@0.5** | calibrated probability, support threshold 0.5 | probability-weighted guidance |
| B3D@0.05, M2D@0.05 | binary / probability, wider decoupled support | secondary comparisons |

Within each pair, the two methods share **the same support cells and floor geometry** and differ only in the values on the map.

## From pixels to paths

<img src="docs/figures/perception_to_planning.png" alt="Nine panels for one scene: clean render, noisy detector input, ground-truth mirror mask, detector probability before and after temperature scaling with an identical 0.5 boundary, contact points per image column, projected floor maps with probability and binary values, and the stored planned paths with the true mirror base" width="100%">

*One scene, end to end. Panels tagged "ground truth" are never seen by the planner. Temperature scaling (T = 0.811) sharpens the probabilities but leaves the 0.5 boundary unchanged, so which image columns count and where they land on the floor do not depend on T; only the floor-map values in panel 7 do. In this scene most floor cells have values near 1, so the two maps look alike; 13% of the cells are below 0.9 (lowest 0.51, the lighter cells), and there the probability map repels paths less strongly than the binary map.*

## Safety and path cost

<img src="docs/figures/safety_efficiency.png" alt="Scatter of collision rate against extra path length relative to unguided planning for B3A, M2A, B3D and M2D with 95% intervals; the probability-weighted methods sit lower and further left than the binary methods" width="520">

*Collision rate against extra path length relative to unguided planning, at the one guidance strength tested (λ = 1); lower-left means fewer collisions and shorter paths. Bars are 95% whole-scene bootstrap intervals for each method separately (descriptive). They are not the paired comparison: the inference uses per-scene paired differences ([contrasts](docs/RESULTS.md#confirmatory-results)). This is not a trade-off curve across guidance strengths, and nothing here shows that one method is better at other settings.*

## Limitations

- **Simulation only.** Synthetic MuJoCo scenes from one generator; no real images, no physical robot, no robot dynamics. The robot is a 15 cm disc and only the mirror counts as an obstacle.
- **One detector checkpoint** (seed 0 of three) and **one corruption** (image noise, std 0.05).
- **Matched nominal λ = 1** does not equalize effective guidance strength between binary and probability maps, and it is not a validation-selected operating point for either.
- **Small effects:** about 1 percentage point of collisions and 3 cm of path length.
- **Raised mirrors** violate the projection's floor-contact assumption: M2A collides on 17.2% of their paths, against 6.9% for mirrors that touch the floor.
- **Surrogate guidance cost.** The log-survival term is not an exact collision probability, because neighbouring floor cells describe the same event.
- **Simple planner prior.** Five path templates with an exact score, not a learned trajectory model.

## Quick start

The public test suite needs only NumPy, SciPy, pandas, Pillow, Matplotlib and pytest: no data, checkpoints, GPU or secrets.

```bash
git clone https://github.com/ava-28/ai360-mirror-planning.git
cd ai360-mirror-planning
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-ci.txt
python -m pytest            # 83 pass; 23 skip because they need unreleased artifacts (reasons are printed)
```

Rendering scenes needs the full environment (`requirements.txt`) and an OpenGL backend (on a headless Linux machine, EGL or OSMesa). A preview writes nothing to `data/`:

```bash
pip install -r requirements.txt
python environment/scenes/generate_dataset.py --preview 16
```

Full setup (dataset generation and validation, detector training, exploratory planning runs) is in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md), which marks the commands that were run in a clean clone and those that were only inspected.

## Reproducibility and documentation

| | Public | Reproducible from this repository |
|---|---|---|
| Dataset v1 generator, configuration and split files | yes | yes, regenerated from seeds |
| Detector training, calibration and evaluation code | yes | yes, by retraining (weights are not committed) |
| Planner, projection, guidance and confirmatory pipeline code | yes | the code runs; the confirmatory numbers need the inputs below |
| Exploratory results E1-E5 (tables and figures) | yes | yes |
| Confirmatory summary, figures, figure scripts and SHA-256 hashes of private artifacts | yes | summary only |
| Confirmatory configuration, scene metadata, frozen inputs, per-path outputs, detector checkpoint | **no** | **not yet** |

The confirmatory analysis code is public, but its frozen inputs are held back until the project is final; their SHA-256 hashes are published in [results/summary_confirmatory/](results/summary_confirmatory/SUMMARY.md#integrity-sha-256-of-private-artifacts). The figure and animation scripts (`experiments/visualization/`) need those inputs too.

| Document | Contents |
|---|---|
| [docs/RESULTS.md](docs/RESULTS.md) | confirmatory tables and figures, strata, controls, scene galleries, animation verification, detector results, exploratory experiments |
| [docs/METHOD.md](docs/METHOD.md) | mathematical formulation, pipeline and module map, methods and baselines, references |
| [docs/STATISTICS.md](docs/STATISTICS.md) | hypotheses, e-tests, multiplicity, intervals, sensitivity analyses |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | environments, full setup, tests, seeds, public and private artifacts, repository layout |
| [PROJECT_GUIDELINES.md](PROJECT_GUIDELINES.md) | course policy, attribution and the relationship to MATH 448 |

## Attribution

This is an individual AI 360 project. The diffusion planner in `trajectory_planner/` is an independent implementation written for this repository. It does not import, copy or modify code from the separate MATH 448 group project (Ava Ahmadi and Kaitlyn Hao), whose sampler the course proposal had originally planned to reuse; that project is credited where its ideas are referenced ([PROJECT_GUIDELINES.md](PROJECT_GUIDELINES.md)). Guidance at the Tweedie estimate, temperature scaling and the calibration metrics are established methods and are not claimed as new. Implementation was AI-assisted and disclosed per course policy (see `JOURNAL.md`). Thanks to Prof. Leonid Sigal and Prof. Evan Shelhamer.

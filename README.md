# Calibrated Mirror Perception as Guidance for Diffusion Path Planning

**AI 360 (Deep Learning), University of British Columbia** · Ava Ahmadi (individual project) · Instructors: Prof. Leonid Sigal, Prof. Evan Shelhamer

[![tests](https://github.com/ava-28/ai360-mirror-planning/actions/workflows/tests.yml/badge.svg)](https://github.com/ava-28/ai360-mirror-planning/actions/workflows/tests.yml)

Mirrors are a known failure case for camera-based navigation: an RGB camera sees the reflected room, so a mirror can look like open floor. This project builds a simulated perception-to-planning pipeline and tests one question in a pre-specified experiment.

## Research question

When a mirror detector guides a diffusion path planner, does keeping the detector's **calibrated per-pixel probabilities** give fewer collisions and shorter paths than guiding with a **thresholded (binary) mask**, when the detector, the floor geometry and the nominal guidance strength are the same?

## Main findings

Confirmatory experiment, run once from a frozen protocol on 4,000 new simulated mirror scenes (image noise std 0.05, nominal guidance strength λ = 1, 16 sampled paths per scene):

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
- The confidence intervals are descriptive whole-scene bootstrap intervals; decisions used the pre-specified e-tests.

Full tables, strata, controls and exploratory experiments: [docs/RESULTS.md](docs/RESULTS.md).

## Key visualizations

<img src="docs/figures/confirm_methods.png" alt="Collision rate and extra path length for each method in the confirmatory experiment" width="850">

*Collision rate (left) and extra path length relative to unguided planning (right) per method, with 95% whole-scene bootstrap intervals; 4,000 confirmatory scenes. This figure's intervals come from a resampling run separate from the frozen analysis and can differ from the tables in the second decimal.*

<img src="docs/figures/confirm_gallery_random.png" alt="Eight randomly drawn confirmatory scenes with sampled paths for B1, B3A and M2A" width="850">

*Eight confirmatory scenes **drawn at random**, with no condition on the outcome. Top: detector mirror probability over the noisy input image. Bottom: 16 sampled paths per method (grey: unguided B1; black: binary B3A; blue: probability-weighted M2A), the projected floor map (blue dots) and the true mirror base (orange); colliding paths out of 16 are printed above each map. Random scenes include failures: in one, every method collides in all 16 paths.*

## Architecture

```text
MuJoCo scene (seeded) ── render RGB 256×256, add image noise
        │
SegFormer-B0 mirror logits ── temperature scaling (T fitted on validation)
        │
Column support + contact row ── back-project through the camera onto a 2 cm floor grid, dilate by the robot radius
        │
Floor map p_c ── M2: calibrated probabilities · B3: binary
        │
Log-survival guidance ── gradient applied at the Tweedie estimate of the clean path
        │
Guided reverse VP-SDE ── analytic Gaussian-mixture prior, 500 steps, 16 paths
        │
Exact clearance to the true mirror, path length
```

The planner's prior is an analytic Gaussian mixture over smooth path templates, so the diffusion score is computed exactly rather than learned; this isolates the guidance term from score-network error. The diffusion sampler is NumPy and runs on the CPU. Detector training and inference use PyTorch and select CUDA, Apple MPS or the CPU, whichever is available. Formulation and module map: [docs/METHOD.md](docs/METHOD.md).

## Methods overview

| Method | Floor-map values | Role |
|---|---|---|
| B1 | none (no guidance) | unguided reference |
| B3A@0.5 | binary, support threshold 0.5 | binary-mask baseline |
| **M2A@0.5** | calibrated probability, support threshold 0.5 | probability-weighted guidance |
| B3D@0.05 | binary, wider decoupled support | secondary comparison |
| M2D@0.05 | calibrated probability, wider decoupled support | secondary comparison |

Within each pair (A or D), the two methods share **the same support cells and floor geometry** and differ only in the values on the map. The decoupled (D) construction is defined in [docs/METHOD.md](docs/METHOD.md#methods-and-baselines).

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

Generating the full dataset, validating it, training the detector and running the exploratory planning experiments are described in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md), which marks the commands that were run in a clean clone and those that were only inspected.

## Reproducibility status

| | Public | Reproducible from this repository |
|---|---|---|
| Dataset v1 generator, configuration and split files | yes | yes, regenerated from seeds |
| Detector training, calibration and evaluation code | yes | yes, by retraining (weights are not committed) |
| Planner, projection, guidance and confirmatory pipeline code | yes | the code runs; see below for the confirmatory numbers |
| Exploratory results E1-E5 (tables and figures) | yes | yes |
| Confirmatory summary, figures and SHA-256 hashes of private artifacts | yes | summary only |
| Confirmatory configuration, scene metadata, frozen inputs, per-path outputs, detector checkpoint | **no** | **not yet** |

The confirmatory numbers cannot yet be reproduced end to end from public files: the analysis code is public, but its frozen inputs are held back until the project is final. Their SHA-256 hashes are published in [results/summary_confirmatory/](results/summary_confirmatory/SUMMARY.md#integrity-sha-256-of-private-artifacts) so they can be checked when released.

## Documentation

| Document | Contents |
|---|---|
| [docs/METHOD.md](docs/METHOD.md) | mathematical formulation, pipeline and module map, methods and baselines, references |
| [docs/RESULTS.md](docs/RESULTS.md) | confirmatory design and tables, strata, controls, exploratory experiments, figures |
| [docs/STATISTICS.md](docs/STATISTICS.md) | hypotheses, e-tests, multiplicity, intervals, sensitivity analyses |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | environments, full setup, tests, seeds, public and private artifacts, repository layout |
| [results/summary_confirmatory/](results/summary_confirmatory/SUMMARY.md) | released confirmatory summary (Markdown and JSON) and integrity hashes |
| [PROJECT_GUIDELINES.md](PROJECT_GUIDELINES.md) | course policy, attribution and the relationship to MATH 448 |

## Attribution

This is an individual AI 360 project. The diffusion planner in `trajectory_planner/` is an independent implementation written for this repository. It does not import, copy or modify code from the separate MATH 448 group project (Ava Ahmadi and Kaitlyn Hao), whose sampler the course proposal had originally planned to reuse; that project is credited where its ideas are referenced ([PROJECT_GUIDELINES.md](PROJECT_GUIDELINES.md)). Guidance at the Tweedie estimate, temperature scaling and the calibration metrics are established methods and are not claimed as new. Implementation was AI-assisted and disclosed per course policy (see `JOURNAL.md`). Thanks to Prof. Leonid Sigal and Prof. Evan Shelhamer.

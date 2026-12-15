# AI 360: Diffusion Path Planning Around Mirrors with Calibrated Perception

**Course:** AI 360 (Deep Learning), University of British Columbia
**Author:** Ava Ahmadi (individual project)
**Instructors:** Prof. Leonid Sigal, Prof. Evan Shelhamer
**Status:** 🚧 **in progress**: course project, not final. Results below are preliminary.

## Summary

This project steers a score-based diffusion path planner with the per-pixel probabilities of a fine-tuned SegFormer
mirror detector, instead of a thresholded mask. Mirrors are a known failure case for robot perception: an RGB camera
sees the reflected scene, so a mirror can look like free space. Here the detector's mirror probabilities are projected
onto the floor and enter the reverse-time sampler as a collision-avoidance guidance term. The study tests how detector
calibration (ECE, temperature scaling), guidance strength and the number of sampler steps affect collision rate and
path length, on 5,500 rendered MuJoCo scenes (4,000 train / 500 val / 1,000 test) plus a 200-scene held-out split.
A separate 10,000-scene confirmatory set exists and is not yet released.

Source of truth for the plan: the submitted proposal, "Calibrated Mirror Perception as Guidance for Diffusion Path
Planning" (see `admin/proposals/README.md`).

**Research question (proposal).** When perception enters a diffusion planner as a log-probability of safety, how do
detector calibration, guidance scale and sampler discretization jointly determine collision rate and path efficiency,
and does this beat hard thresholding at matched compute?

**Hypotheses (proposal).**
- H1: Where the detector is uncertain, probability-based (log-survival) guidance gives a better collision-rate versus
  path-length trade-off than a thresholded mask.
- H2: Overconfident probabilities cause unnecessary detours and underconfident ones cause collisions; calibrated
  probabilities minimize collisions at fixed path length.
- H3: The best guidance scale depends on the sampler; few-step samplers degrade first.

**Scope.** Simulation only (MuJoCo), RGB only, fixed elevated camera.

## Repository structure

```text
AI360/
├── README.md, JOURNAL.md, PROJECT_GUIDELINES.md, requirements.txt
├── environment/         MuJoCo scene generator (scenes/), rendering/, dependency locks (planning/, analysis/)
├── data/                metadata/ and splits/ (tracked); rendered images and masks are Git-ignored
├── perception/          SegFormer model, dataset, corruptions, training, inference, evaluation
├── calibration/         temperature scaling, calibration metrics (ECE, NLL, Brier)
├── geometry/            camera model and floor projection of mirror probabilities
├── guidance/            method_2_pixel_uncertainty/ (log-survival guidance); methods 1 and 3 are placeholders
├── trajectory_planner/  diffusion trajectory planner (Gaussian-mixture prior, VP-SDE, reverse sampler), own tests
├── planning/integration/  guided reverse sampler connecting perception to the planner
├── experiments/         E1 detector, E2 baselines, E3-E5 sweeps, projection, U1 and held-out evaluation code
├── scripts/             entry points: dataset validation, overnight E1 / planning runs, Colab packing
├── tests/               calibration and projection tests
├── notebooks/           E1_segformer_colab.ipynb (alternative to local MPS training)
├── configs/             dataset configuration
├── results/             E1-E5 summary tables and figures; paired statistics in tables/
├── admin/, literature/, theory/, research_extension/   proposal notes, reading notes, theory notes, future work
└── checkpoints/         Git-ignored (model weights are not committed)
```

Not committed: rendered images, masks, model checkpoints, virtual environments, per-scene bulk run outputs, and results
that will be released once the project is final.

## Setup

Python **3.12.0** (CPython), tested on macOS (Apple silicon, PyTorch MPS for detector training).

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Two exact `pip freeze` locks are kept:

| environment | lock | used for |
|---|---|---|
| planning / detector (`.venv`) | `environment/planning/requirements-planning.lock.txt` (= `requirements.txt`) | rendering, detector, calibration, planning; numpy 2.5.5, torch 2.15.0, transformers 5.26.0, mujoco 4.0.1 |
| statistical analysis (`.venv-analysis`) | `environment/analysis/requirements-analysis.lock.txt` | paired statistics and analysis; numpy 2.2.6, scipy 1.18.1, pandas 2.3.3 |

```bash
python3.12 -m venv .venv-analysis
.venv-analysis/bin/pip install -r environment/analysis/requirements-analysis.lock.txt
```

**Data.** Scenes are regenerated from `configs/dataset_v1.json` and their seeds with
`environment/scenes/generate_dataset.py`. The metadata and split files in `data/` are tracked, so a regenerated dataset
can be checked against them. The 10,000-scene confirmatory metadata (`data/metadata/confirm.jsonl`, not committed) is
regenerated the same way from its own configuration and seeds; a regenerated copy must have SHA-256
`8911af11993d2fa36f614fb12a9cc0de2d2fd444ea053af6ee7b3865faf3f26f`.

## Running

```bash
source .venv/bin/activate
# tests
python tests/test_calibration.py && python tests/test_projection_guidance.py && python tests/test_projection_support.py
python -m trajectory_planner.tests.run_tests
python scripts/validate_dataset.py

# training and evaluation
bash scripts/overnight_e1.sh            # E1: zero-shot baseline, fine-tuning (3 seeds), temperature scaling, evaluation (MPS)
bash scripts/overnight_planning.sh      # E2-E5 planning runs (CPU)
python -m experiments.collect_planning  # matched summary tables and figures
python -m experiments.paired_stats      # paired scene-clustered bootstrap statistics
```

## Figures

**Guided planning examples.** Eight scenes drawn at random from those where unguided planning (B1, grey) hit the
mirror in at least 8 of 16 paths and probability guidance (M2A, blue) in none; binary-mask guidance (B3A) in black.
Blue shading: detector probability in the image and the floor map that guides B3A and M2A; orange: true mirror base.
Detector input with noise 0.05, lambda = 1. These scenes are selected successes, not a random sample of outcomes.

<img src="docs/figures/gallery_successes.png" alt="Guided planning examples: B1, B3A and M2A paths" width="800">

**Detector predictions (E1, test scenes).** RGB input, ground-truth mask, zero-shot ADE20K baseline and the three
fine-tuned SegFormer seeds, with per-image IoU. The last two rows are mirror-free scenes.

<img src="results/E1/figures/qualitative_test.png" alt="E1 qualitative detector predictions" width="700">

**Calibration (E1, test).** Reliability diagrams for pixel- and column-level probabilities, before and after
temperature scaling; the dashed line is perfect calibration.

<img src="results/E1/figures/reliability_test.png" alt="E1 reliability diagrams" width="700">

**Planning with an oracle mask (E2).** 16 sampled paths per scene from start (green) to goal (red star) with no
perception (B1), with the exact mirror position (B0), and with guidance from the ground-truth mask (B2). Grey: B2 occupancy map from the ground-truth mask; black:
true mirror; red: paths that collide.

<img src="results/E2_oracle/figures/examples.png" alt="E2 oracle planning examples" width="600">

## Current status (in progress)

Numbers below are copied from files in `results/`; nothing here is a final result.

- [x] **Dataset v1** rendered in MuJoCo: 4,000 / 500 / 1,000 / 200 scenes with disjoint seed ranges
  (`data/splits/`, `scripts/validate_dataset.py`).
- [x] **Trajectory planner** (`trajectory_planner/`): exact Gaussian-mixture score, VP-SDE, reverse
  Euler-Maruyama, with tests.
- [x] **E1 detector** (`results/E1/e1_table.md`): SegFormer-B0 (ADE20K) fine-tuned, 3 seeds. Test IoU 0.9575-0.9596
  across seeds (held-out split 0.9562-0.9584); image AUROC 1.0. Zero-shot ADE20K "mirror" class: IoU 0.0003, AUROC
  0.756. Temperatures fitted on validation: 0.811-0.852 (fine-tuned), 2.601 (zero-shot). Pixel ECE after temperature
  scaling 0.0003 (fine-tuned) and 0.0135 (zero-shot) on test.
- [x] **E2-E5 planning** (detector seed 0, 16 trajectories per scene; `results/E2_main`, `E3_guidance`,
  `E4_temperature`, `E5_sampling`). E2 main (`results/E2_main/table.md`): collision rate 0.318 with no perception (B1)
  and 0.106 with probability guidance (M2). Paired, scene-clustered bootstrap (`results/tables/paired_E2.md`,
  unadjusted for multiple comparisons): M2 − B1 = −21.2 pp [−26.1, −16.5]; M2 versus the thresholded-mask baselines
  B2 and B3 is not distinguishable.
- [x] Corrected floor projection with temperature-independent support (`geometry/projection/floor_projection.py`,
  `tests/test_projection_support.py`).
- [ ] Controlled planning experiments under detector uncertainty and confirmatory evaluation: in progress, not yet
  released.
- [ ] Final report and presentation (Dec 20).

## Methodological notes

- **Retracted reading.** An earlier summary compared each sweep (first 100 test scenes) with E2 over 200 scenes and
  suggested that temperatures other than the fitted one lower collisions. On matched scenes there is no such effect;
  `experiments/collect_planning.py` now uses matched scenes and seeds.
- **Projection.** The proposal's contact rule depends on the temperature. The corrected projection
  (`supported_map`) decides which image columns count, and where they touch the floor, from the logits alone, so the
  geometry is identical at every temperature and only the probability values change. The original functions are kept
  and still reproduce E2-E5.
- **Guidance cost.** sum_c w_c log(1 − p_c) is treated as a surrogate guidance cost, not an exact collision
  probability: neighbouring floor cells describe the same event, so lambda = 1 has no Bayesian meaning. Guidance
  strengths are compared through collision / path-length trade-offs.
- **Limitations.** Raised mirrors violate the floor-contact assumption; planning used detector seed 0 only.

## Relationship to MATH 448

AI 360 does not depend on the MATH 448 repository. The diffusion planner used here is an independent implementation
inside this repository (`trajectory_planner/`; see its README for the relationship and the AI-use disclosure). Nothing
here imports, copies, links or modifies MATH 448 code. The proposal describes the sampler as reused from the MATH 448
group project; AI 360 uses its own implementation and credits that project where its ideas are referenced.

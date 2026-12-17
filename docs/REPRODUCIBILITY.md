# Reproducibility and setup

[← README](../README.md) · [Method](METHOD.md) · [Results](RESULTS.md) · [Statistics](STATISTICS.md)

## What was checked, and how

Commands are marked **tested** if they were run from a fresh clone of this branch in an isolated Linux environment (Ubuntu 22.04 arm64 VM; Python 3.10.12 and 3.12.16, clean virtual environments) on 2026-12-17, and **inspected** if only the script and its arguments were read. Nothing expensive (dataset rendering, detector training, planning runs) was executed for this check.

| Command | Status |
|---|---|
| `pip install -r requirements-ci.txt` | tested (Python 3.10 and 3.12) |
| `python -m pytest` | tested: 83 passed, 23 skipped (Python 3.10 and 3.12) |
| `python -m trajectory_planner.tests.run_tests` | tested: 17 passed |
| `python tests/test_calibration.py` (and the two projection test scripts) | tested |
| `pip install -r requirements.txt` | dependency resolution tested on Linux, Python 3.12 (`uv pip install --dry-run`); not installed |
| `python environment/scenes/generate_dataset.py --preview 16` | mujoco 4.0.1 installs on Linux, Python 3.12; rendering **not verified**: the test machine has no OpenGL library (EGL or OSMesa) |
| `python environment/scenes/generate_dataset.py` (full dataset) | inspected |
| `python scripts/validate_dataset.py` | inspected |
| `bash scripts/overnight_e1.sh`, `bash scripts/overnight_planning.sh` | inspected |
| `python -m experiments.collect_planning`, `python -m experiments.paired_stats` | inspected |

## Environments

| File | Use |
|---|---|
| `requirements-ci.txt` | minimal, unpinned ranges for the public test suite (NumPy, SciPy, pandas, Pillow, Matplotlib, pytest) |
| `requirements.txt` | full pinned planning, rendering and detector environment (`pip freeze`, CPython 3.12.0, macOS); includes torch, transformers and mujoco |
| `environment/analysis/requirements-analysis.lock.txt` | pinned statistics environment (SciPy, pandas, pytest), CPython 3.12.0 |

On Linux, `requirements.txt` resolves to the default PyTorch wheels, which pull in the CUDA runtime libraries (several GB). A CPU-only machine can install PyTorch from the PyTorch CPU index first.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
python3.12 -m venv .venv-analysis
.venv-analysis/bin/pip install -r environment/analysis/requirements-analysis.lock.txt
```

## Tests

```bash
pip install -r requirements-ci.txt
python -m pytest
```

`pytest.ini` limits collection to `tests/`, `trajectory_planner/tests/`, `experiments/confirm/` and `experiments/heldout/`. The same command runs in GitHub Actions on Ubuntu with Python 3.10 and 3.12 (`.github/workflows/tests.yml`); CI needs no data, checkpoints, GPU or secrets.

**Skipped tests.** 23 tests compare against unreleased artifacts (stored held-out runs, frozen records, detector logits): `experiments/confirm/test_core.py` (1, skipped at module level) and 22 of the 25 tests in `experiments/confirm/test_e2e_confirm.py`. In a public clone they skip and print the missing paths. They are not silently skipped elsewhere: if only some of those private artifacts are present, or if `AI360_REQUIRE_PRIVATE_ARTIFACTS=1` is set, a missing file is an error (`experiments/confirm/private_artifacts.py`). The private validation environment runs with that variable set.

## Full exploratory pipeline

Run from the repository root with the full environment active. These steps are long (rendering, detector fine-tuning, planning); none of them was run for this check.

```bash
# 1. Generate dataset v1 (train, val, test, test_heldout) from configs/dataset_v1.json.
#    Images and masks are written to data/rgb/ and data/masks/ (Git-ignored); metadata and split
#    files are rewritten in data/metadata/ and data/splits/ and can be compared with the tracked copies.
python environment/scenes/generate_dataset.py
#    quick checks: --preview 16 (writes nothing to data/), or --splits val --limit 20

# 2. Validate the generated dataset and the camera model.
python scripts/validate_dataset.py

# 3. E1: zero-shot evaluation, fine-tuning (seeds 0, 1, 2), temperature scaling, evaluation.
bash scripts/overnight_e1.sh

# 4. E2-E5 planning runs (uses the stored detector logits from step 3; the sampler runs on the CPU).
bash scripts/overnight_planning.sh

# 5. Summary tables, figures and paired statistics.
python -m experiments.collect_planning
python -m experiments.paired_stats
```

Detector training and inference use CUDA, Apple MPS or the CPU, whichever is available (`perception/training/train.py`, `perception/inference/predict.py`).

## Figures and animation

The README and `docs/` figures and the animation are drawn by `experiments/visualization/` from the stored confirmatory records. Those records are private until the project is final, so these scripts run only where they exist; they read the research folder without writing to it and write figures to `--out`.

```bash
python -m experiments.visualization.results_figures      --data-root /path/to/research/folder --out docs/figures
python -m experiments.visualization.perception_breakdown --data-root /path/to/research/folder --out docs/figures
python -m experiments.visualization.architecture_diagram --data-root /path/to/research/folder --out docs/figures
python -m experiments.visualization.diffusion_animation  --data-root /path/to/research/folder --out docs/media
```

All four were run for this release (Linux VM, Python 3.10, NumPy 2.2.6, Matplotlib 3.10, ffmpeg for the GIF and MP4). `results_figures` first checks every per-method and per-stratum rate it draws against the frozen analysis and stops if one differs. `diffusion_animation` re-runs the sampler on one scene and writes `animation_provenance.json`, which compares its final paths with the stored records ([RESULTS.md](RESULTS.md#diffusion-animation)). The animation is stored as a GIF (4.3 MB, shown in the README) and an MP4 (1280 × 574, 4.3 MB).

## Seeds

Dataset scenes are seeded by split (train seeds 0-3,999; the other splits use disjoint ranges in `configs/dataset_v1.json`). Image noise and the sampler are seeded by a scene's position in the frozen scene list, so results do not depend on worker count or execution order. Detector fine-tuning uses seeds 0, 1 and 2; planning uses the seed-0 detector.

## Public and private artifacts

| Artifact | Public | Notes |
|---|---|---|
| Dataset v1 generator, configuration, split files | yes | regenerate and compare with `data/metadata/` |
| Detector training and calibration code | yes | weights are not committed; retrain with `scripts/overnight_e1.sh` |
| Planner, projection, guidance, confirmatory pipeline code | yes | `experiments/confirm/` |
| E1-E5 summary tables and figures | yes | `results/` |
| Confirmatory summary tables, figures and figure scripts | yes | `results/summary_confirmatory/`, `docs/figures/`, `experiments/visualization/` (scripts need the private records) |
| Confirmatory configuration, scene metadata, frozen inputs and logits | **no** | held back until the project is final; SHA-256 hashes published |
| Per-trajectory confirmatory outputs | **no** | as above |
| Detector checkpoint | **no** | large; checkpoint file hashes recorded in the frozen design |

The confirmatory numbers therefore **cannot yet be reproduced end to end from public files alone**: the analysis code is public, but its frozen inputs are not. The released summary records the SHA-256 of every private artifact so they can be verified when released.

## Repository structure

```text
├── README.md, JOURNAL.md, PROJECT_GUIDELINES.md
├── requirements.txt, requirements-ci.txt, pytest.ini
├── .github/workflows/    CPU-only CI for the public test suite
├── environment/          MuJoCo scene generator, rendering, dependency locks
├── configs/              dataset configuration
├── data/                 tracked metadata and split files (images and masks are regenerated)
├── perception/           SegFormer model, dataset, corruptions, training, inference
├── calibration/          temperature scaling; ECE, NLL, Brier
├── geometry/projection/  camera model; floor projection (original, supported and decoupled maps)
├── guidance/             log-survival guidance (method 2)
├── trajectory_planner/   analytic GMM prior, VP-SDE, exact score, Tweedie, sampler, tests
├── planning/integration/ guided reverse sampler connecting perception to the planner
├── experiments/          E1-E5, held-out, ablation and confirmatory pipelines; visualization/ figure scripts
├── scripts/              entry points (dataset validation, overnight runs, Colab packing)
├── tests/                calibration and projection tests
├── results/              E1-E5 tables and figures; confirmatory summary
└── docs/                 method, results, statistics, reproducibility; figures and animation
```

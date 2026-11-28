# Experiments

Experiment designs and configurations. Completed outputs go to `results/runs/<experiment_id>/` (same convention as MATH 448: `README.md`, `configuration.json`, `metrics.csv`, `metadata.json`, `figures/`, `tables/`, `notes.md`). Every run is listed in `INDEX.md`.

| Folder | Experiment (proposal) | Hypothesis |
|---|---|---|
| `E1_detector/` | Perception quality and calibration: zero-shot vs fine-tuned, before and after temperature scaling | (supports H2) |
| `E2_baselines/` | Main comparison of baselines and methods on shared test scenes | H1 |
| `E3_guidance/` | Guidance-scale sweep; collision rate vs path length | H1 |
| `E4_calibration/` | Temperature sweep; collision rate vs calibration error | H2 |
| `E5_sampling/` | Sampler type and step-count sweep | H3 |
| `robustness/` | Partial mirror views or decoys | H1 |

Experiment designs are written by the author; none exist yet. Each design note should state: question, hypothesis, variables, fixed parameters (including seeds and test scenes), metrics, and the comparison it supports.

Run IDs: `YYYY-MM-DD_<E#>_<short_name>`. Additional fields recorded for AI 360 runs: detector checkpoint and training seed, temperature, guidance scale, method (1, 2, or 3), MATH 448 package version or commit, and device (CPU, MPS, or Colab GPU).

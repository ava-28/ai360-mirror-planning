# Experiment Runs

Same storage convention as the MATH 448 project:

```text
results/runs/
└── <experiment_id>/
    ├── README.md            copy of _TEMPLATE.md, filled in
    ├── configuration.json
    ├── metrics.csv
    ├── metadata.json        commit (and MATH 448 commit), environment, device, seeds, runtime
    ├── figures/
    ├── tables/
    └── notes.md
```

`raw/` and `scratch/` inside a run folder are Git-ignored. Checkpoints stay in `checkpoints/` (Git-ignored); record their file names and training seeds in `metadata.json`.

Workflow: commit code, run from a clean working tree, save outputs here, add a row to `experiments/INDEX.md`, commit, push.

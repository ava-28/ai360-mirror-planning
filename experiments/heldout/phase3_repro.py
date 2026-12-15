# Phase 3 reproducibility record: input hashes, seeds, versions, commands.
#   python -m experiments.heldout.phase3_repro -> results/heldout/phase3_power_design/repro.json
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy

from experiments.heldout import phase3_lib as L

P3 = Path("results/heldout/phase3_power_design")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
inputs = [L.run_dir(c, m, l) / "per_trajectory.csv" for c in L.CONDS for m in L.METHODS for l in L.LAMS]
inputs += [L.run_dir("none", "B1", 0.0) / "per_trajectory.csv", Path("results/heldout_freeze/scenes.txt"),
           Path("results/heldout_freeze/frozen.json"), Path("data/metadata/test.jsonl"),
           Path("results/heldout/exploratory_phase2/family.csv"), Path("configs/dataset_v1.json"), P3 / "SPEC.md"]
scripts = sorted(Path("experiments/heldout").glob("phase3_*.py")) + [Path("experiments/heldout/test_phase3_lib.py")]
scripts += sorted(Path("experiments/confirm").glob("*.py"))
bench = sorted(Path("outputs/phase3_benchmark").glob("*.json"))
outputs = sorted(p for p in P3.rglob("*") if p.is_file() and p.name != "repro.json" and "_quick" not in p.name)
rec = {"generated": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "python": sys.version, "numpy": np.__version__,
       "pandas": pd.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
       "platform": platform.platform(),
       "environment_note": "isolated venv (numpy 2.2.6, pandas 2.3.3 as in Phase 2); the project .venv lacks pandas/scipy",
       "seeds": {"phase2_signflip_reproduction": 20261213, "audit_1e6_draws": 20261215, "audit_holm_flip": 20261216,
                 "descriptive_bootstrap": 20261214, "power_simulations_base": 20261217,
                 "assurance": 20261218, "sequence": 20261316, "power_final_base": 20261218, "sequence_final": 20262217,
                 "benchmark_planning_seeds": "scene position in results/heldout_freeze/scenes.txt (as frozen)"},
       "commands": ["python -m pytest experiments/heldout/test_phase3_lib.py -q",
                    "python -m experiments.heldout.phase3_audit", "python -m experiments.heldout.phase3_descriptives",
                    "python -m experiments.heldout.phase3_power --workers 12", "python -m experiments.heldout.phase3_power_final --workers 14",
                    "python -m experiments.heldout.phase3_compute",
                    ".venv/bin/python -m experiments.confirm.test_core 6",
                    "python -m pytest experiments/confirm/test_launcher.py -q",
                    ".venv/bin/python -m experiments.confirm.benchmark threads",
                    ".venv/bin/python -m experiments.confirm.benchmark planning --n-scenes 24 --workers 4 --pause 0 --suffix _pilot",
                    ".venv/bin/python -m experiments.confirm.benchmark planning --n-scenes 96 --workers 4 6 8 9 10 12 --pause 30",
                    ".venv/bin/python -m experiments.confirm.benchmark planning --n-scenes 96 --workers 8 --pause 0 --suffix _repeat",
                    ".venv/bin/python -m experiments.confirm.benchmark render --n 24",
                    ".venv/bin/python -m experiments.confirm.benchmark detector --n 64 --threads 6 4 1",
                    "python -m experiments.heldout.phase3_runtime",
                    "python -m experiments.heldout.phase3_clipping",
                    "python -m pytest experiments/heldout/test_phase3_lib.py experiments/confirm/ -q",
                    ".venv/bin/python -m experiments.confirm.audit --smoke outputs/phase3_benchmark/w4_s24_smoke_r6",
                    "python -m experiments.confirm.analyze --smoke outputs/phase3_benchmark/w4_s24_smoke_r6",
                    ".venv/bin/python -m experiments.confirm.launcher --mode benchmark --workers 4 --n-scenes 24 --tag w4_s24_review4",
                    ".venv/bin/python -m experiments.confirm.audit --smoke outputs/phase3_benchmark/w4_s24_review4",
                    "python -m experiments.confirm.analyze --smoke outputs/phase3_benchmark/w4_s24_review4",
                    "python -m experiments.heldout.phase3_power_revised --workers 14",
                    "python -m experiments.heldout.phase3_power_revised --workers 14 --bound 8",
                    "python -m experiments.confirm.mutation_check",
                    ".venv/bin/python -m experiments.confirm.audit --smoke outputs/phase3_benchmark/w4_s24_smoke_r7",
                    "python -m experiments.confirm.analyze --smoke outputs/phase3_benchmark/w4_s24_smoke_r7",
                    ".venv/bin/python -m experiments.confirm.audit --smoke outputs/phase3_benchmark/w4_s24_smoke_r8",
                    "python -m experiments.confirm.analyze --smoke outputs/phase3_benchmark/w4_s24_smoke_r8",
                    "python -m experiments.heldout.phase3_figures", "python -m experiments.heldout.phase3_repro"],
       "input_sha256": {str(p): sha(p) for p in inputs}, "script_sha256": {str(p): sha(p) for p in scripts},
       "output_sha256": {str(p): sha(p) for p in outputs},
       "benchmark_record_sha256": {str(p): sha(p) for p in bench},
       "scope_note": "no new environment generated and no confirmatory scene; the compute benchmark re-planned 96 previously evaluated held-out scenes (results identical to stored runs) and re-ran the detector on 64 existing test images"}
(P3 / "repro.json").write_text(json.dumps(rec, indent=1))
print("repro.json written,", len(outputs), "outputs hashed")

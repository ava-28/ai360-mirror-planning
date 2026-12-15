# AI 360 Research Journal (individual)

Individual notes for AI 360 only. Collaborative MATH 448 notes belong in the MATH 448 repository.

Newest entry on top.

---

## Entry template

### YYYY-MM-DD

- **Contributor:** Ava Ahmadi
- **Tasks completed:**
  -
- **Research decisions:**
  -
- **Open questions:**
  -
- **Blockers:**
  -
- **Next steps:**
  -

---

## Entries

### 2026-12-07

- **Contributor:** Ava Ahmadi (implementation AI-assisted; disclosed per course policy)
- **Tasks completed:**
  - Phase 1 audit of E1-E5: method definitions, scenes, seeds, collision rule, temperature handling.
  - Corrected `collect_planning.py` to compare sweeps with E2 on identical scenes and seeds; old summary kept as
    `results/planning_summary_v1_confounded.md`.
  - Paired scene-clustered bootstrap statistics (`results/tables/paired_E2.md`, `paired_sweeps.md`), labelled as
    unadjusted for multiple comparisons. M2 vs B1: -21.2 pp [-26.1, -16.5]. M2 vs B2 and vs B3: no detectable
    difference. M2 vs B0: +3.8 pp, entirely from raised mirrors.
  - Corrected floor projection (temperature-independent support) added next to the original, 6 tests.
    Validation rule selected pi_s = 0.5.
  - Per-trajectory logging in `run_e2.py`; same-support ablation methods B3A, M1A, M2A.
  - Perception-only uncertainty audit on validation (seed 0, no retraining): 12 corruptions + 3 natural strata.
- **Research decisions:**
  - Retracted the reading that changing the temperature reduces collisions or detours (confounded comparison).
  - The weighted log-survival term is a surrogate guidance cost, not an exact collision probability.
  - 500 steps is the provisional sampler reference (not a convergence claim).
  - Guidance strength to be tuned per method family on validation; compare Pareto fronts.
- **Open questions:**
  - Do noise / blur levels with real detector uncertainty (noise 0.05, blur 2) separate M2 from B3 in planning?
  - Is a lower support threshold worth its larger contact error once detections are uncertain?
- **Blockers:** none.
- **Next steps:** controlled planning experiment under uncertainty on validation scenes (awaiting approval).

### 2026-12-06 / 12-07 (overnight)

- **Contributor:** Ava Ahmadi
- **Tasks completed:**
  - Dataset v1 validated (0 errors) and camera model checked against renders.
  - E1: zero-shot evaluation; fine-tuning of 3 seeds on MPS; temperature scaling; reliability diagrams.
  - Oracle pipeline (B0, B1, B2) on 200 mirror scenes; E2 main, E3, E4, E5 planning runs.
- **Research decisions:** first report uses E1 + oracle pipeline + E2 (proposal checkpoint).

### 2026-12-05

- **Contributor:** Ava Ahmadi
- **Tasks completed:** independent trajectory planner in `trajectory_planner/` (17 tests, validation figures).
- **Research decisions:** AI 360 uses its own planner; no dependency on the MATH 448 repository.

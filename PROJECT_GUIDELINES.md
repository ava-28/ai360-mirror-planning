# AI 360 Project Guidelines

Extends the workspace-level `PROJECT_GUIDELINES.md`.

## 1. Course policy

- AI 360 permits AI tools with disclosure. Confirm the exact disclosure requirement before each report and disclose accordingly. Implementation in this repository was AI-assisted (see `JOURNAL.md` and `trajectory_planner/README.md`).
- This is an individual project. All perception, calibration, geometry, guidance and planning work in this repository is the author's own.

## 2. Relationship to MATH 448

- **Current state.** The diffusion planner used by AI 360 is an independent implementation in `trajectory_planner/`, written for this repository from the equations in the AI 360 proposal. It does not import, copy, link or modify code from the MATH 448 repository, and no MATH 448 code is installed as a dependency. All reported AI 360 results use this implementation.
- **MATH 448 is a separate group project** (Ava Ahmadi and Kaitlyn Hao) with its own repository, deliverables and review process. It is not part of this repository, and its joint implementation was not used here. Credit the MATH 448 project where its ideas are referenced, and do not describe MATH 448 work as AI 360 output or AI 360 code as MATH 448 output.
- **Shared foundations.** Both projects rest on the same established mathematics (VP-SDE, exact Gaussian-mixture score, reverse Euler-Maruyama; Song et al., 2021).
- **History.** The submitted AI 360 proposal planned to reuse the MATH 448 sampler through a package installation. The earlier version of these guidelines required, for that route, credit to both collaborators in every report, written permission from both instructors for the cross-course reuse (kept in `admin/`), and no changes to MATH 448 code from this project. AI 360 later replaced that route with its own implementation (`trajectory_planner/README.md`, "Relationship to the MATH 448 framework"). Reports should state which sampler was used, and the change should be confirmed with the instructors if the course requires it.

## 3. Claims

- The guidance identity, chance constraints, temperature scaling and calibration metrics are established methods; they are not claimed as new.
- Method 3 (object-level geometric uncertainty) is an optional future extension, not a claimed contribution and not a course deliverable.
- A hypothesis is not supported if its effect falls inside the confidence intervals; null results are reported.
- Pre-specified confirmatory claims are worded as rejections of null hypotheses, with their estimands stated (for example, the clipped path-length estimand); exploratory results are labelled as exploratory.

## 4. Data and models

- Generated datasets, rendered images, masks and model checkpoints are Git-ignored. Record generator configuration, seeds and split definitions (tracked in `data/metadata/` and `data/splits/`) so data can be regenerated.
- Splits are by scene seed; the test set is never used for tuning (temperature and guidance scale are chosen on validation data).
- Pretrained weights are downloaded by documented commands, never committed.

## 5. Evaluation

- All methods run on the same test scenes and seeds (paired comparisons).
- Report 95% bootstrap intervals over scenes and results over detector training seeds.
- Report perception and planning metrics separately for full and partial mirror views.

## 6. Privacy and release

- The repository is public. Unpublished results, confirmatory inputs and outputs, design documents and extensions stay Git-ignored until the project is final (see `.gitignore`); release aggregates only, with SHA-256 hashes of the held-back files.
- Do not add collaborators without an explicit decision.
- Original proposals containing the student number stay in `admin/proposals/original/` (Git-ignored).

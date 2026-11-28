# AI 360 Project Guidelines

Extends the workspace-level `PROJECT_GUIDELINES.md`.

## 1. Course policy

- AI 360 permits AI tools with disclosure. Confirm the exact disclosure requirement before each report and disclose accordingly.
- This is an individual project. All perception, calibration, geometry, and guidance work is the author's own.

## 2. Boundary with MATH 448

- The diffusion sampler is MATH 448 joint work (Ava Ahmadi and Kaitlyn Hao). Use it only through a package installation; credit both collaborators in every report that uses it.
- Do not modify MATH 448 code from this project. Needed changes are proposed in the MATH 448 repository through its normal review process.
- Keep written confirmation that both instructors permit the cross-course reuse in `admin/` (Git-ignored if it contains personal information).

## 3. Claims

- The guidance identity, chance constraints, temperature scaling, and calibration metrics are established methods; they are not claimed as new.
- Method 3 (object-level geometric uncertainty) is an optional future extension, not a claimed contribution and not a course deliverable.
- A hypothesis is not supported if its effect falls inside the confidence intervals; null results are reported.

## 4. Data and models

- Generated datasets, rendered images, masks, and model checkpoints are Git-ignored. Record generator configuration, seeds, and split definitions (tracked in `data/metadata/` and `data/splits/`) so data can be regenerated.
- Splits are by scene seed; the test set is never used for tuning (temperature and guidance scale are chosen on validation data).
- Pretrained weights are downloaded by documented commands, never committed.

## 5. Evaluation

- All methods run on the same test scenes and seeds (paired comparisons).
- Report 95% bootstrap intervals over scenes and results over detector training seeds.
- Report perception and planning metrics separately for full and partial mirror views.

## 6. Privacy

- This repository is private to the author. Do not add collaborators without an explicit decision.
- Original proposals containing the student number stay in `admin/proposals/original/` (Git-ignored).

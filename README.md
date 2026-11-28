# AI 360: Diffusion Path Planning Around Mirrors with Calibrated Perception

**Course:** AI 360 (Deep Learning), University of British Columbia
**Author:** Ava Ahmadi (individual project)
**Instructors:** Prof. Leonid Sigal, Prof. Evan Shelhamer
**Repository:** private, owner access only

Source of truth: the submitted proposal, "Calibrated Mirror Perception as Guidance for Diffusion Path Planning" (see `admin/proposals/README.md`).

## Research objective

Mirrors are a known failure case for robot perception: an RGB camera sees the reflected scene, so a mirror can look like free space. The usual pipeline thresholds a mirror mask and treats it as a hard obstacle, discarding the detector's uncertainty. This project studies what happens when a segmentation network's per-pixel mirror probabilities, projected onto the floor as an occupancy map, enter a diffusion planner directly as a chance-of-collision guidance term, and why that requires **calibrated** probabilities.

**Research question (proposal).** When perception enters a diffusion planner as a log-probability of safety, how do detector calibration, guidance scale, and sampler discretization jointly determine collision rate and path efficiency, and does this beat hard thresholding at matched compute?

**Hypotheses (proposal).**

- H1: Where the detector is uncertain, probability-based (log-survival) guidance gives a better collision-rate versus path-length trade-off than a thresholded mask.
- H2: Overconfident probabilities cause unnecessary detours and underconfident ones cause collisions; calibrated probabilities minimize collisions at fixed path length.
- H3: The best guidance scale depends on the sampler; few-step samplers degrade first.

## Scope

Simulation only (MuJoCo), RGB only, fixed camera, about four weeks. The trajectory sampler is reused from the MATH 448 project (oracle obstacle positions); all perception, calibration, geometry, and uncertainty-guidance work is new to this course.

## Three perception-to-planning methods

These are the conceptual levels of the study. They are documented here only; none is implemented or mathematically developed.

| Method | Name | Description | Status |
|---|---|---|---|
| 1 | Deterministic perception | Thresholded mirror detection; deterministic obstacle representation. Corresponds to the proposal's hard-threshold baseline. | Core (baseline) |
| 2 | Pixel-level uncertainty | Calibrated per-pixel mirror probabilities projected to an occupancy map; probability-based guidance. Corresponds to the proposal's soft-cost and log-survival methods. | Core (main study) |
| 3 | Object-level geometric uncertainty | Probability distributions over plausible mirror geometries; structured uncertainty guidance. | **Optional future research extension.** Not an established novel contribution and not a course deliverable. |

Code and notes for each method live in `guidance/method_1_deterministic/`, `guidance/method_2_pixel_uncertainty/`, and `guidance/method_3_object_uncertainty/`. Method 3 planning lives in `research_extension/object_level_uncertainty/`.

## Intended methodology (per the proposal; not yet carried out)

1. **Data (D1):** rendered MuJoCo mirror scenes from a fixed elevated RGB camera, with ground-truth masks from segmentation rendering; mirror absent in half the scenes; splits by scene seed. Fallback if MuJoCo reflections are inadequate: composite the mirror region from a reflected camera.
2. **Trajectory prior (D2):** analytic Gaussian-mixture trajectory prior, sampled with the MATH 448 sampler (no planner is trained).
3. **Perception:** SegFormer-B0 pretrained on ADE20K, fine-tuned as a binary mirror segmenter; the zero-shot ADE20K "mirror" class as a baseline.
4. **Calibration:** temperature scaling fitted on validation data; temperature also varied deliberately to create over- and underconfident maps.
5. **Geometry:** projection of mirror probabilities to a floor-plane occupancy map.
6. **Guidance:** perception-dependent guidance of the reverse-time sampler (Methods 1 and 2), with an importance-sampled exact reference to separate sampler error from perception error.
7. **Evaluation:** paired comparisons on shared test scenes and seeds; perception metrics (IoU, calibration metrics) and planning metrics (collision rate, success rate, path length, clearance, compute).
8. **Optional (D3):** real-photo mirror datasets to check calibration of the fine-tuned detector.

## Experiments (proposal)

| Folder | Experiment |
|---|---|
| `experiments/E1_detector/` | Perception quality and calibration |
| `experiments/E2_baselines/` | Main comparison of methods and baselines |
| `experiments/E3_guidance/` | Guidance-scale sweep (H1) |
| `experiments/E4_calibration/` | Temperature sweep (H2) |
| `experiments/E5_sampling/` | Sampler and step-count sweep (H3) |
| `experiments/robustness/` | Robustness slice (partial views or decoys) |

## Current progress (as of 2026-11-27)

- [x] Proposal submitted; topic discussed with and permitted by Prof. Sigal.
- [ ] Synthetic mirror rendering test (next milestone).
- [ ] Scene generator and dataset.
- [ ] Detector fine-tuning and calibration.
- [ ] Projection and guidance.
- [ ] Experiments E1 to E5, robustness.
- [ ] First report, final report, presentation.

No implementation, simulation, or experiment is recorded as complete.

## Milestones (from the proposal)

| Date (2026) | Milestone | Done |
|---|---|---|
| Nov 24 (week of) | Initial environment and mirror rendering milestone | [ ] |
| Dec 1 (week of) | Detector fine-tuning, calibration, and integration milestones | [ ] |
| Dec 7 | First report | [ ] |
| Dec 8 (week of) | Calibration and sampler experiments | [ ] |
| Dec 15 (week of) | Robustness experiments and final revisions | [ ] |
| Dec 20 | Final report and presentation | [ ] |

Proposal checkpoints: if MuJoCo reflections are unusable by Nov 26, use the reflected-camera composite; if the full pipeline is not running by Dec 4, the first report covers E1 with the oracle-mask pipeline.

## Deliverables

- First report (Dec 7), final report (by Dec 20), presentation (Dec 20).
- One tested repository containing data generator, detector and calibration, projection, guidance terms, and experiments.

## Directory structure

```text
AI360/
├── README.md, PROJECT_GUIDELINES.md, JOURNAL.md, .gitignore
├── admin/               proposals/ (originals Git-ignored), deadlines/, meeting_notes/
├── literature/          papers/ (Git-ignored), reading_notes/, bibliography/
├── theory/              perception, calibration, uncertainty, geometry, conditional_guidance
├── environment/         mujoco/, scenes/, assets/, mirrors/, rendering/, camera/
├── data/                raw/, processed/, rgb/, masks/ (Git-ignored); metadata/, splits/ (tracked)
├── perception/          models/, training/, inference/, evaluation/
├── calibration/         temperature_scaling/, metrics/, reliability/
├── geometry/            projection/, occupancy/, mirror_representation/
├── guidance/            method_1_deterministic/, method_2_pixel_uncertainty/, method_3_object_uncertainty/
├── planning/integration/  connection to the MATH 448 sampler
├── notebooks/
├── experiments/         E1 to E5, robustness; INDEX.md
├── configs/, checkpoints/ (Git-ignored), tests/, scripts/
├── results/             figures/, tables/, summaries/, runs/, logs/
├── reports/             first_report/, final_report/, presentation/
└── research_extension/  literature_gaps/, object_level_uncertainty/, mathematical_questions/, publication_planning/
```

## Dependencies (planned, not installed)

Separate virtual environment local to this repository (`.venv/`, Git-ignored), never shared with MATH 448: PyTorch (with MPS on Apple silicon), a SegFormer implementation with pretrained ADE20K weights, MuJoCo, NumPy, SciPy, Matplotlib, Jupyter, plus the MATH 448 diffusion package (below). Versions are chosen and verified at setup time, then recorded.

### Future environment setup

```bash
cd AI360
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# install the packages actually needed, then record exact versions:
python -m pip freeze > requirements-lock.txt
python -c "import torch; print(torch.backends.mps.is_available())"   # MPS check
```

Google Colab is optional, for detector fine-tuning only. If used, record the GPU type and package versions in each run's metadata, and keep datasets and checkpoints out of Git.

## Dependency on MATH 448

AI 360 reuses the diffusion sampler written jointly by Ava Ahmadi and Kaitlyn Hao in MATH 448. Rules:

- MATH 448 never depends on AI 360.
- AI 360 never copies MATH 448 code and never modifies `sys.path`.
- AI 360-specific code (perception, calibration, projection, guidance terms) stays in this repository.
- Reuse requires confirmation that both instructors permit it, and every report credits both MATH 448 collaborators.

### Intended future installation (only after the MATH 448 package exists)

Once MATH 448 contains an installable package (`diffusion_core`, with its own `pyproject.toml`), install it into **this** project's environment.

During development, an editable install from the sibling folder (relative path, no absolute paths):

```bash
cd AI360
source .venv/bin/activate
python -m pip install -e ../MATH448
```

For reproducible experiments, pin an exact tagged version instead, and record the MATH 448 commit in each run's metadata:

```bash
python -m pip install "git+https://github.com/<owner>/<math448-repo>.git@<tag>"
```

Before relying on it, agree with the MATH 448 collaborator on a stable interface and a tag (for example `planner-v1.0`). Integration code lives in `planning/integration/`.

## Legacy material

An earlier AI 360 project folder (noise-aware semantic calibration for diffusion inpainting, plus an educational interactive lab) sits next to this workspace in the same parent folder. It was left in place unchanged. Its `03_proposal/` folder holds the source of the submitted mirror proposal.

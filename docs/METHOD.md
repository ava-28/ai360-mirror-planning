# Method

[← README](../README.md) · [Results](RESULTS.md) · [Statistics](STATISTICS.md) · [Reproducibility](REPRODUCIBILITY.md)

## Problem setting

| | |
|---|---|
| Problem | Planning collision-free paths when the obstacle (a mirror) is visible only through an uncertain image detector |
| Perception | SegFormer-B0 (ADE20K-pretrained) fine-tuned on 4,000 rendered scenes; temperature scaling fitted on validation |
| Planner | Score-based diffusion (VP-SDE) over 64-waypoint paths with an analytic Gaussian-mixture prior; no learned denoiser |
| Guidance | Gradient of a weighted log-survival cost over a floor occupancy map, applied at the Tweedie estimate of the clean path |
| Main comparison | Probability-weighted map (M2A) vs binary map (B3A): same support, geometry and λ |
| Evaluation | Exact continuous segment-to-segment clearance; 16 paths per scene; paired over scenes |
| Scope | Simulation only (MuJoCo), RGB only, one fixed camera, one detector checkpoint |

The submitted course proposal ("Calibrated Mirror Perception as Guidance for Diffusion Path Planning") posed a broader set of questions about calibration, guidance strength and sampler discretization. The confirmatory experiment tests the narrower question in the README; the broader sweeps are exploratory ([RESULTS.md](RESULTS.md#exploratory-experiments)).

## Mathematical formulation

**Paths.** A path is τ ∈ ℝ^{H×2} with H = 64 floor waypoints. The start and goal are fixed, so diffusion runs on the interior z ∈ ℝ^D, D = 2(H − 2).

**Prior.** A Gaussian mixture over five smooth path templates (lateral detours of −1.2, −0.6, 0, 0.6 and 1.2 m) with a shared covariance Σ = K ⊗ I₂, where K is a squared-exponential kernel damped to zero at the endpoints:

p₀(z) = Σₘ πₘ 𝒩(z; μₘ, Σ).

**Forward process.** Variance-preserving SDE (Song et al., 2021), dx = −½β(t)x dt + √β(t) dW, with β linear from 0.1 to 20. Its marginal is again a Gaussian mixture, pₜ(x) = Σₘ πₘ 𝒩(x; aμₘ, a²Σ + (1 − a²)I), so the score ∇ log pₜ is **computed exactly**; nothing is learned. This isolates the effect of the guidance term from score-network error.

**Perception to floor map.** The detector gives logits l_{vu} per image row v and column u. A column is *supported* if maxᵥ l_{vu} exceeds a logit level set by a support threshold πₛ at the fitted temperature T. Its contact row (the lowest row above that level) is back-projected through the known camera onto a 2 cm floor grid, then dilated by the 15 cm robot radius. Each supported cell gets a value p_c:

- probability-weighted (M2): p_c = σ(maxᵥ l_{vu} / T), the temperature-calibrated column probability;
- binary (B3): p_c = 1 − 10⁻³ on every supported cell.

The support (which cells count, and where they land) depends only on the logits and πₛ, so M2 and B3 differ **only** in the values p_c.

**Guidance cost.** For a path τ,

g(τ) = Σ_c w_c(τ) log(1 − p_c),  w_c(τ) = sigmoid((r − minₕ ‖xₕ − c‖) / ε),

with r = 5 cm and ε = 2 cm. Cells near the path contribute log(1 − p_c) ≤ 0, so g is higher for paths that keep away from likely mirror cells. Because one image column is dilated into many neighbouring cells that describe the same event, g is a **surrogate cost**, not an exact log-probability of a collision-free path, and λ = 1 has no Bayesian interpretation.

**Guided reverse process.** Guidance is applied at the Tweedie estimate of the clean path, τ̂₀(x) = E[x₀ | xₜ = x], with the exact Jacobian:

ŝₜ(x) = ∇ log pₜ(x) + λ J(x)ᵀ ∇_τ g(τ̂₀(x)).

Sampling uses reverse-time Euler-Maruyama with 500 steps.

**Evaluation.** A path collides if the exact minimum distance between its polyline and the true mirror segment is below the robot radius (15 cm). The smooth cost above is never used for evaluation.

## Pipeline and module map

```text
MuJoCo scene (seeded)          environment/scenes/generate_dataset.py
   │ render RGB 256×256, add Gaussian noise (std 0.05)     perception/corruptions.py
   ▼
SegFormer-B0 logits            perception/models/segformer.py  (fine-tuned, seed 0)
   │ temperature T = 0.811 (fitted on validation)          calibration/
   ▼
Column support + contact row   geometry/projection/floor_projection.py
   │ back-project through the camera, dilate by robot radius  geometry/projection/camera.py
   ▼
Floor map p_c (2 cm grid)      M2: calibrated probabilities · B3: binary
   │
   ▼
Log-survival guidance          guidance/method_2_pixel_uncertainty/log_survival.py
   │ gradient applied at the Tweedie estimate
   ▼
Guided reverse VP-SDE          planning/integration/guided_planner.py, trajectory_planner/
   │ 16 paths per scene, 500 steps
   ▼
Exact clearance, path length   trajectory_planner/guidance.py (min_clearance)
```

**Compute.** The diffusion sampler, projection, guidance and evaluation are NumPy code that runs on the CPU. Detector fine-tuning (`perception/training/train.py`) and inference (`perception/inference/predict.py`) use PyTorch and pick CUDA, Apple MPS or the CPU, whichever is available; mixed precision is used only on CUDA.

## Methods and baselines

| Method | Map values | Support threshold πₛ | Role |
|---|---|---|---|
| **B1** | none (no guidance) | | unguided reference |
| **B3A@0.5** | binary | 0.5 | binary-mask baseline |
| **M2A@0.5** | calibrated probability | 0.5 | probability-weighted guidance |
| **B3D@0.05** | binary | 0.05, decoupled | binary baseline with a wider support |
| **M2D@0.05** | calibrated probability | 0.05, decoupled | probability-weighted, wider support |

**A vs D configurations.** Lowering the support threshold adds columns but also moves every contact row toward the camera, which confounds "more support" with "different geometry". The D (decoupled) configuration counts columns at πₛ = 0.05 but places each column at its 0.5 contact row where one exists, and otherwise reads the row from a Theil-Sen line fitted to the mirror's bottom edge. A-to-D comparisons are therefore not pure threshold comparisons.

Earlier exploratory baselines (B0 exact mirror position, B2 ground-truth mask, M1 linear soft cost, zero-shot detector) are reported in `results/E2_main/` and `results/E2_oracle/`.

## References

- Song, Sohl-Dickstein, Kingma, Kumar, Ermon, Poole (2021). Score-based generative modeling through stochastic differential equations. ICLR.
- Chung, Kim, McCann, Klasky, Ye (2023). Diffusion posterior sampling for general noisy inverse problems. ICLR.
- Janner, Du, Tenenbaum, Levine (2022). Planning with diffusion for flexible behavior synthesis. ICML.
- Xie et al. (2021). SegFormer: simple and efficient design for semantic segmentation with transformers. NeurIPS.
- Guo, Pleiss, Sun, Weinberger (2017). On calibration of modern neural networks. ICML.
- Yang et al. (2019). Where is my mirror? ICCV.
- Todorov, Erez, Tassa (2012). MuJoCo: a physics engine for model-based control. IROS.
- Bretz, Maurer, Brannath, Posch (2009). A graphical approach to sequentially rejective multiple test procedures. Statistics in Medicine.
- Waudby-Smith, Ramdas (2024). Estimating means of bounded random variables by betting. JRSS-B.

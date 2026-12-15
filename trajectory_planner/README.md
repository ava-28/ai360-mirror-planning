# trajectory_planner

Analytic trajectory diffusion planner for the AI 360 project, implementing dataset D2 and the guided sampler of the submitted proposal ("Calibrated Mirror Perception as Guidance for Diffusion Path Planning"). Nothing here is trained: the prior is a Gaussian mixture, so its noisy score is exact.

NumPy and Matplotlib only (both pinned in `requirements.txt`). Runs on the Apple-silicon CPU; no PyTorch or MPS needed.

## Quick start

From the AI360 repository root, with the project venv active:

```bash
source .venv/bin/activate
python -m trajectory_planner.tests.run_tests      # 17 tests, about 5 s
python -m trajectory_planner.run_validation       # about 3 to 4 min; figures + JSON + tables
python -m trajectory_planner.show_results         # tables only, from the saved JSON (instant)
```

Minimal use:

```python
from trajectory_planner.prior import make_prior
from trajectory_planner.sampler import sample_trajectories
from trajectory_planner import guidance as gd

prior = make_prior()
tau = sample_trajectories(prior, n=500, n_steps=500, seed=0, lam=1.0)  # (500, 64, 2)
print(gd.collides(tau).mean())
```

## Files

| File | Contents |
|---|---|
| `trajectory.py` | Fixed START/GOAL, path templates, interior flattening, path length |
| `prior.py` | Gaussian mixture prior p_0, shared smooth covariance, exact prior sampling |
| `diffusion.py` | VP-SDE schedule beta(t), mean coefficient a(t), forward sampling |
| `score.py` | Exact noisy log-density, score, Hessian-vector product, Tweedie estimate and its Jacobian |
| `guidance.py` | Known-obstacle collision cost and gradient, guidance term, exact clearance for evaluation |
| `sampler.py` | Reverse-time Euler-Maruyama with optional guidance |
| `run_validation.py` | Validation numbers and figures |
| `show_results.py` | Prints the validation tables and saves them to `results/tables/trajectory_planner_validation.md` and `.html` (HTML includes the figures) |
| `tests/` | Correctness tests (`run_tests.py` needs no pytest) |

Outputs: `results/figures/trajectory_planner/01..04_*.png` and `results/summaries/trajectory_planner_validation.json`.

## Notation and conventions

- Trajectory tau in R^{H x 2}, H = 64 waypoints, metres, world frame of `configs/dataset_v1.json` (camera at y = -2.2 looking along +y).
- **Fixed endpoints.** tau_0 = START = (0, -1.5) and tau_{H-1} = GOAL = (0, 2.5) are never diffused. The diffusion state is the flattened interior z = tau[1:-1].reshape(-1) in R^D, D = 2(H-2) = 124, ordered [x_1, y_1, x_2, y_2, ...]. `from_interior` re-attaches the endpoints, so they are exact (error 0.0, not just small).
- **a(t) is the mean coefficient**, a(t) = sqrt(abar_t) in the proposal's DDPM notation. So 1 - abar_t = 1 - a(t)^2 and Tweedie reads tau_hat_0 = (x + (1 - a^2) s)/a. Mixing the two conventions silently breaks Tweedie (audit item 7).
- Batch-first shapes: n samples, M templates, D interior dimension.

## Components

### 1. Fixed start and goal; 2. Templates (`trajectory.py`)

**Purpose.** Define the M modes of the prior: a straight path and lateral detours.

**Equation.** With s_h = h/(H-1) and n the unit normal to GOAL - START,

    mu_m(s) = START + s (GOAL - START) + o_m sin(pi s) n,    o = (-1.2, -0.6, 0, 0.6, 1.2) m.

sin(pi s) vanishes at s = 0 and 1, so every template meets both endpoints exactly.

**Dims.** `template`: scalar -> (H, 2). `templates`: (M,) -> (M, H, 2). `to_interior`: (..., H, 2) -> (..., D). `from_interior`: (..., D) -> (..., H, 2).

**Tests.** Templates hit START/GOAL to 1e-12; lateral offset equals o_m sin(pi s_h); interior round trip is bit-exact.

### 3. Gaussian mixture prior (`prior.py`)

**Purpose.** The analytic trajectory prior of proposal D2, p_0(tau) = sum_m pi_m N(mu_m, Sigma).

**Equations.** On the interior,

    p_0(z) = sum_m pi_m N(z; mu_m, Sigma),    pi_m = 1/M,
    Sigma  = K kron I_2,
    K_ij   = sigma^2 exp(-(s_i - s_j)^2 / (2 ell^2)) sin(pi s_i) sin(pi s_j) + jitter delta_ij,

with sigma = 0.15 m, ell = 0.2, jitter = 1e-4 m^2. The squared-exponential part gives smooth deviations; the sin factors make them vanish at the endpoints; x and y deviations are independent.

**Implementation.** One `eigh` of Sigma at construction: Sigma = U diag(lam) U^T. Exact sampling: z = mu_label + U (sqrt(lam) * eps).

**Dims.** `means` (M, D), `weights` (M,), `cov` (D, D), `eigvals` (D,), `eigvecs` (D, D). `sample_prior(prior, n, rng)` -> z (n, D), labels (n,).

**Tests.** Sigma symmetric positive definite and reconstructed from its eigendecomposition; 20 000 samples reproduce pi_m (to 0.02) and diag(Sigma) (to 10%).

**Assumptions.** One shared Sigma for all modes (what makes the score cheap). Fixed START/GOAL and templates are placed without using any mirror position, so the prior carries no oracle information (audit item 9).

### 4. Variance-preserving forward diffusion (`diffusion.py`)

**Purpose.** The noising process whose reversal is the sampler.

**Equations.**

    dx = -1/2 beta(t) x dt + sqrt(beta(t)) dW,         beta(t) = 0.1 + 19.9 t,  t in [0, 1]
    x_t | x_0 ~ N(a(t) x_0, (1 - a(t)^2) I),            a(t) = exp(-1/2 (0.1 t + 9.95 t^2)).

a(1) = 0.0066, so p_1 is close to N(0, I).

**Dims.** `beta`, `alpha`, `noise_std`: scalar t -> scalar. `forward_sample(x0 (n, D), t, rng)` -> x_t (n, D), eps (n, D).

**Tests.** a(t) equals exp(-1/2 integral of beta), computed numerically (rel. 1e-8); empirical mean and variance of x_t match a x_0 and 1 - a^2.

### 5. Exact score of the noisy mixture (`score.py`)

**Purpose.** s_t(x) = grad log p_t(x), the only "model" the reverse SDE needs.

**Equations.** The VP kernel maps each component to a Gaussian:

    p_t(x) = sum_m pi_m N(x; a mu_m, C_t),                C_t = a^2 Sigma + (1 - a^2) I = U diag(c) U^T,  c = a^2 lam + 1 - a^2
    r_m(x) = pi_m N(x; a mu_m, C_t) / p_t(x)               (responsibilities, via log-sum-exp)
    g_m(x) = -C_t^{-1} (x - a mu_m)
    s_t(x) = sum_m r_m(x) g_m(x)
    grad^2 log p_t(x) = -C_t^{-1} + sum_m r_m g_m g_m^T - s s^T
    tau_hat_0(x) = E[x_0 | x_t = x] = (x + (1 - a^2) s_t(x)) / a           (Tweedie)
    J(x) = d tau_hat_0 / dx = (I + (1 - a^2) grad^2 log p_t(x)) / a       (symmetric)

**Implementation.** Everything is computed in rotated coordinates y = U^T x, where C_t is diagonal, then rotated back. Cost per call is O(n M D) plus two (n, D) x (D, D) products. The Hessian is never formed; `hessian_vector` returns (grad^2 log p_t) v directly.

**Dims.** `log_prob`: (n, D) -> (n,). `responsibilities`: (n, D) -> (n, M). `score`, `tweedie`: (n, D) -> (n, D). `hessian_vector`, `tweedie_vjp`: (n, D), (n, D) -> (n, D).

**Tests.** Score vs central finite differences of `log_prob` at t in {0.005, 0.05, 0.3, 0.7, 1}; max relative error 1e-11 to 1e-9 (tolerance 1e-5). Single-Gaussian case vs the closed form -C^{-1}(x - a mu). Hessian-vector and Tweedie-Jacobian products vs finite differences of `score` and `tweedie`. Tweedie is the identity as t -> 0.

### 6. Reverse-time Euler-Maruyama (`sampler.py`)

**Purpose.** Draw samples of p_0 (unguided) or of the guided target.

**Equations.** Reverse SDE from t = 1 to T_MIN = 1e-3,

    dx = [-1/2 beta x - beta s_hat_t(x)] dt + sqrt(beta) dW_bar,

discretised with N steps, dt = (1 - T_MIN)/N:

    x <- x + (1/2 beta(t) x + beta(t) s_hat_t(x)) dt + sqrt(beta(t) dt) z,     z ~ N(0, I),

starting from x ~ N(0, I) and omitting the noise on the last step.

**Dims.** `reverse_em(prior, n, n_steps, rng, lam, use_jacobian)` -> z (n, D). `sample_trajectories(prior, n, n_steps, seed, lam, ...)` -> tau (n, H, 2).

**Approximations.** (i) x_1 ~ N(0, I) instead of p_1 (a(1) = 0.0066); (ii) Euler-Maruyama discretisation error; (iii) stopping at T_MIN adds variance 1 - a(T_MIN)^2 ~ 1e-4 m^2 (about 1 cm). The validation shows all three are negligible at N = 500.

### 7. Differentiable collision guidance for a known obstacle (`guidance.py`)

**Purpose.** The oracle-obstacle guidance (baseline B0 setting): steer samples away from a known floor segment, through the proposal's guided score.

**Equations.** Obstacle: segment [p_a, p_b] = [(-0.5, 0.8), (0.5, 0.8)] (a 1 m mirror footprint, 2 cm thick), robot radius 0.15 m, r_safe = 0.15 + 0.01 + 0.05 = 0.21 m. With d_h the distance from waypoint x_h to the segment and q_h the closest segment point,

    c(tau) = sum_h softplus((r_safe - d_h)/eps),     eps = 0.05,     log P(S | tau) := -c(tau)
    dc/dx_h = -sigmoid((r_safe - d_h)/eps) / eps * (x_h - q_h)/d_h
    s_hat_t(x) = s_t(x) + lambda grad_x log P(S | tau_hat_0(x)) = s_t(x) - lambda J(x)^T grad_tau c(tau_hat_0(x)).

The Jacobian J is kept exactly via `tweedie_vjp` (`use_jacobian=False` drops it, the common DPS shortcut). Only interior waypoints receive gradient.

**Evaluation geometry is separate.** `min_clearance` computes the exact distance between each polyline segment and the obstacle segment (segment-segment distance with an intersection test), minus the half-thickness. A sample collides if that clearance is below the robot radius. The smooth cost is never used to score collisions (audit item 10).

**Dims.** `collision_cost`: (n, H, 2) -> (n,). `collision_cost_grad`: (n, H, 2) -> (n, H, 2). `guidance_term`: (n, D) -> (n, D). `min_clearance`, `collides`: (n, H, 2) -> (n,).

**Tests.** Cost gradient vs finite differences; hand cases for `min_clearance` (crossing line -> -0.01; vertical line at x = 1 -> 0.49); guidance at lambda = 1 at least halves the collision rate.

**Assumptions.** Known obstacle position (oracle). log P(S | tau) here is a smooth penalty, not a calibrated probability; the perception-driven log-survival term of the proposal replaces it later (`guidance/method_2_pixel_uncertainty/`).

### 8. Fixed endpoints

Handled structurally (Notation above): endpoints are outside the diffusion state, and the guidance gradient is restricted to interior waypoints. Validation reports a maximum endpoint error of exactly 0.0 over all 16 000 sampled trajectories.

## Validation results

From `python -m trajectory_planner.run_validation` (2000 samples, 500 Euler-Maruyama steps, seeds fixed in the script). Full numbers: `results/summaries/trajectory_planner_validation.json`.

| Check | Result |
|---|---|
| Endpoints, max abs error | 0.0 |
| Score vs finite differences, max rel. error over 5 times | 9.7e-10 |
| Unguided mode frequencies: TV to pi (reverse EM / exact samples) | 0.015 / 0.0145 |
| Unguided lateral std / true, middle half of path (reverse EM / exact samples) | 1.014 / 1.011 |
| Unguided collision rate (reverse EM / exact samples) | 0.504 / 0.493 |
| Same seed run twice | bit-identical |

Guidance sweep (Jacobian kept unless noted):

| lambda | collision rate | mean path length (m) | median clearance (m) |
|---|---|---|---|
| 0 | 0.471 | 4.53 | 0.17 |
| 0.1 | 0.109 | 4.77 | 0.55 |
| 0.3 | 0.021 | 4.85 | 0.59 |
| 1 | 0.014 | 4.89 | 0.61 |
| 3 | 0.012 | 4.92 | 0.62 |
| 10 | 0.011 | 4.96 | 0.65 |
| 1, no Jacobian | 0.018 | 4.88 | 0.61 |

Straight line length: 4.00 m. Unguided reverse diffusion matches the exact prior at the level of exact-sample noise. Guidance cuts collisions about 40-fold, mainly by moving mass from the straight and ±0.6 m modes to the ±1.2 m detours, at the cost of longer paths.

**Known limitation: thin-obstacle tunnelling.** The residual ~1% collisions at large lambda are all straight-mode paths whose consecutive waypoints lie on opposite sides of the 2 cm segment (each waypoint 2 to 6 cm away, the connecting line crossing it). For a waypoint facing the middle of a segment, the distance gradient points perpendicular to the segment, so it can push waypoints apart along the path but cannot move the path sideways. Escape happens only through mode reweighting at early times. Evaluating the cost at 4 interpolated points per polyline segment was tested and did not change the rate (1.1%). This is a property of distance-based costs on thin walls and will also apply to occupancy cells along a mirror. Report it rather than hide it.

Expected run time on an M-series MacBook: tests a few seconds, validation a few minutes (about 3.5 min on the cloud machine used to generate the committed numbers). Results should match to floating-point precision; tiny last-digit differences across machines or NumPy builds are possible.

## Relationship to the MATH 448 framework

- **What this is.** An independent implementation inside this repository, written from the equations in the AI 360 proposal (D2, guided score, Tweedie estimate). It does not import, copy, link (no symlink, no submodule, no package dependency) or modify anything from the MATH 448 repository. No MATH 448 code was opened or copied while writing it; the only prior contact was a read-only repository audit on Dec 3 (project doc `mirror-audit-and-roadmap.md`), whose notation warning (item 7) is followed here.
- **Why it exists.** The AI 360 experiments need a working sampler now (first report Dec 7). MATH 448 is a separate, shared course project with its own deliverables and review process; it is unaffected by this code.
- **Overlap.** Both rest on the same established mathematics (VP-SDE, exact Gaussian-mixture score, reverse Euler-Maruyama; Song et al. 2021). This code is not MATH 448 work and should not be submitted or described as MATH 448 output, and MATH 448 work should not be credited to this code.
- **Differences from the proposal's wording.** The proposal says the trajectory sampler is reused from MATH 448. With this module, AI 360 uses its own implementation instead. `PROJECT_GUIDELINES.md` §2 still describes the package-installation route; update both documents (and, if needed, confirm with the instructors) before the report states which sampler was used.
- **AI-tool disclosure.** This module was written with an AI assistant (Claude). AI 360 permits AI tools with disclosure (`PROJECT_GUIDELINES.md` §1); disclose it in the report.

## Out of scope here

Per the proposal, this module stops at the oracle obstacle. Perception, calibration, floor projection, the log-survival term, the SNIS exact reference and the experiments live elsewhere in the repository. Hidden-object localisation, active perception and structured (object-level) mirror uncertainty are not part of this project.

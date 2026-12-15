# Causal ablation and benchmark (design, fixed before any run)

Written 2026-12-07 19:51 Vancouver time, after the held-out freeze (results/heldout_freeze/FROZEN.md) and before any
run below. Exploratory: the idea and the 0.9 threshold come from looking at the same U1 noise scenes. This is not a
confirmatory test and does not replace any method. Changes after the first run are listed at the bottom.

## Question

Does turning down unreliable obstacle cells explain why M2D collides less than B3D under noise?

## Arms

All arms use the decoupled 0.05 support on noise_0.05: same detector outputs, same cells, same start noise, same seeds
(scene k of results/U1/scenes.txt uses seed k), same 500 steps, 16 paths. Only the cell weight changes. With
v0 = log(1 - 0.999) and rho(p) = log(1 - p) / v0, the weight of a cell is v0 times:

| arm | cells with p < 0.9 | cells with p >= 0.9 |
|---|---|---|
| binary (= B3D) | 1 | 1 |
| low muted | rho(p) | 1 |
| uniform | alpha_s | alpha_s |
| probabilistic (= M2D) | rho(p) | rho(p) |
| high muted (extra) | 1 | rho(p) |

The extra arm completes the 2 x 2 design, so the share that comes from each group of cells can be separated.

**Uniform control.** alpha_s is one number per scene, set so that the uniform arm pushes as hard as the low-muted arm:
alpha_s = norm of the low-muted guidance term / norm of the binary one, both as the root mean square over the 16 paths
of the unguided chain at t = 0.9, 0.8, 0.7, 0.6 (Jacobian included, lambda = 1). alpha_s = 1 if the binary norm is below 1e-6.

**Second control for strength.** Every arm runs at lambda 0.5, 1 and 2, and arms are compared at the same extra path
length (0.25 m), as in U1. A uniform change of strength only moves a method along its own curve.

## Scenes

All 154 eligible noise validation scenes of U1. The five influential scenes (010166, 010429, 010392, 010070, 010164) and
the five where binary wins most (010386, 010399, 010206, 010091, 010250) are also reported one by one.
Mirror-free scenes are left out: none of them has a supported cell, so every arm equals no guidance there.

## Numerical sensitivity (the ten scenes above, lambda = 1)

- 500 vs 1000 steps, same seed.
- Four more sampler seeds at 500 steps (seed k + 1000 j, j = 1..4), the same for every arm.

## Measures

- Gradient: direction (cosine with binary and with probabilistic; whether the sideways push points to the safer side)
  and size (norm ratio to binary), on the same unguided states for every arm.
- Planning: collision rate, extra path length over the unguided path with the same seed.
- Deformation: longest step between waypoints (stretched = at least 0.20 m), roughness, mean distance from the
  unguided path with the same seed.

## Analysis

Collision differences at 0.25 m extra path, with U1's front rule, its 149:116 weights and 2000 paired bootstrap draws of
scenes within strata; also the plain difference at lambda = 1. Share explained = (binary - low muted) / (binary -
probabilistic), with its bootstrap interval.

How it will be read, decided now:

1. Selective muting lowers collisions: low muted is below binary **and** below uniform, with both 95% intervals excluding 0.
2. It explains most of M2D's gain: rule 1 holds and the share explained is at least 50%.
3. If uniform does as well as low muted, weaker guidance is enough to explain the gain.
4. No multiple-testing claim is made; the intervals describe this set of scenes.

What it can show: changing only these weights, with everything else identical, changes collisions in this simulator.
That is causal evidence about the weights. It does not by itself show the pathway (wrong-side push, then stretched
paths), which stays supporting evidence.

## Benchmark

- One process, one math thread, run one after another on the Linux VM on the MacBook, after the ablation has finished.
- Scenes: 24 noise scenes with a detection, 8 from each third by number of cells (evenly spaced within each third).
- Methods: B1, B3A@0.5, M2A@0.5, B3D@0.05, M2D@0.05; lambda 1, 500 steps, 16 paths.
- Five repeats. Within a repeat, scenes and methods are in a seeded random order. Two warm-up runs at every start are thrown away.
- Timed separately: image loading, detector on the CPU (one image at a time), projection, weight setup, guidance
  gradient, prior score, everything else in the sampler, total.
- Memory: peak resident memory of a fresh process per method on a small, a middle and a large map.
- Check: the timed sampler must give exactly the same paths as the production sampler.
- Equal cost: the 90% interval of the M2 / B3 time ratio lies within 0.95 to 1.05.

## Changes after the first run

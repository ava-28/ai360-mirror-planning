# U1: planning under detector uncertainty (design, fixed before any U1 result)

Written 2026-12-07, before the pilot was run. Changes after this point are listed at the bottom with a reason.

## Question (within the proposal's H1)

Probabilistic guidance gives a better safety / efficiency trade-off than binary guidance when perception is
genuinely uncertain. Split into two hypotheses that are never mixed:

- **H1a (weighting).** With identical geometric support, probability weighting (M2A) beats binary weighting (B3A).
  Comparisons: M2A vs B3A at pi_s = 0.5, and M2A vs B3A at pi_s = 0.05.
- **H1b (support).** Keeping low-confidence spatial evidence helps, with the weighting held fixed.
  Comparisons: M2A at pi_s = 0.05 vs 0.5, and B3A at pi_s = 0.05 vs 0.5.
- **Secondary (form of weighting).** M1A vs M2A at pi_s = 0.5 (linear vs log-survival-style values).

## Fixed elements

- Detector: fine-tuned SegFormer-B0 seed 0, unchanged. T = T_fit = 0.811 (clean validation) in every condition.
- Perception inputs: the audited validation logits, recomputed and saved by
  `experiments/E1_detector/uncertainty_audit.py --save-logits` (CPU), for clean, noise_0.05, blur_2 and blur_4
  (blur_4 is a declared failure condition: recall 0.14 in the audit).
- Projection: corrected support projection (`supported_map`), level = T_fit * logit(pi_s).
- Planner: 500 Euler-Maruyama steps (provisional reference), 16 trajectories per scene, sampler seed = position
  of the scene in the scene list, so every method, condition and lambda starts from the same x_1 and uses the same
  noise sequence.
- Guidance strength: lambda in {0.3, 1, 3, 10} for every guided method, each method tuned on its own.
- References: B1 (no perception, condition independent), B0 (true segment) and B2 (true mask, original projection)
  run once on clean data for every lambda; they do not depend on image corruption.

## Pilot scenes

Validation, fixed rule: the first 8 floor-contact, the first 8 raised-mirror and the first 8 mirror-free scenes
by scene id (24 scenes). The pilot is exploratory: its intervals are reported but no confirmatory claim is made
from it.

## Metrics

Per trajectory (from `per_trajectory.csv`): collision, minimum clearance, success (collision-free), path length,
roughness, wide detour, runtime. Per condition (perception, same scenes): share of true mirror pixels with
0.05 < q < 0.95, support recall of true mirror columns, phantom obstacles (mirror-free images with any supported
column; supported columns outside the mirror in mirror images).

- Collision rate: mean over mirror scenes (goal not inside the footprint), reported overall, floor contact, raised.
- Path cost: path excess = path length minus B1's path length on the same scene and seeds (mirror scenes).
- Unnecessary detours: wide-detour rate on mirror-free scenes minus B1's.

## Pareto fronts and matched-path-length comparison (fixed in advance)

For each method and condition the four lambdas give points (E, C) = (mean path excess, collision rate).
The front is the set of non-dominated points, sorted by E. The collision rate at a path budget E* is the linear
interpolation along the front between the two points that bracket E*. It is **not reported** when E* lies
outside the observed E range of either method being compared (no extrapolation).

Budgets: E* in {0.10, 0.25, 0.50} m. For a comparison A vs B at budget E*, the difference C_A(E*) - C_B(E*) gets
a paired, scene-clustered bootstrap interval: scenes are resampled once per replicate (2000 replicates) and the
same resampled scenes are used for every method, lambda and condition, after which fronts and interpolations
are recomputed.

## Configuration-selection rule (for the full U1, fixed now)

For each method and condition, on validation scenes: choose the lambda with the lowest collision rate among
those with path excess <= 0.25 m and unnecessary-detour excess <= 5 percentage points; ties go to the smaller
lambda; if none qualifies, take the smallest lambda. The selected configurations are frozen before any
held-out evaluation.

## Discretization check

On blur_2 with lambda in {1, 3}, run B3A and M2A at pi_s = 0.5 and M2A at pi_s = 0.05 with 1000 steps as well as
500. Report whether the ordering of methods changes. This is not a convergence test.

## Changes after the pilot started

- Pilot scene rule changed before any run: the first 16 mirror scenes by id held only 5 floor-contact mirrors
  (31% vs 56% in validation), so the pilot uses the first 8 floor-contact, 8 raised and 8 mirror-free scenes.
- `run_e2.py` looked for a default support-selection file even when every method named its own pi_s; the first
  batch of corrected-projection runs stopped with an error and were rerun after the fix (no results affected).
- Analysis bug: path and detour excess of the 1000-step runs had been computed against B1 at 500 steps. Added
  B1 at 1000 steps and compare each step count with its own B1.
- The percentile intervals for differences read off interpolated 4-point fronts sometimes put the estimate at
  their edge; they are reported but flagged as unreliable. Proposed for the full U1: a denser lambda grid.
- Finding that affects H1b: lowering the support level also moves every contact point 5-16 cm toward the camera,
  which partly offsets the raised-mirror overshoot, so pi_s 0.05 vs 0.5 mixes "more evidence" with a geometric
  shift. A decoupled variant is proposed for the full U1 (awaiting approval).
- Approved 2026-12-07 11:21 with refinements; the full U1 below supersedes the pilot settings where they differ.

# Full U1 (written 2026-12-07, after the pilot and the geometry check, before any full-U1 planning run)

## Decoupled support (geometry check done before the run)

Methods B3D, M2D (and the code allows M1D) use `decoupled_map` (geometry/projection/floor_projection.py):

- Columns: those with max logit > level_lo = T_fit * logit(0.05) = -2.389.
- Column that also passes the 0.5 level (logit 0): contact row = its 0.5 edge, so it lands exactly where it lands
  in the 0.5 map (unit test `test_shared_columns_land_where_they_do_at_half`).
- Column that passes only level_lo (no 0.5 edge exists): the mirror's bottom edge is a straight segment, so under a
  pinhole camera it is a straight image line; the row is read off a Theil-Sen line fitted to the 0.5 contact rows of
  the image's doubly supported columns (needs >= 5 of them). Otherwise: the level_lo edge moved up by a fallback
  offset per condition (median, over validation images used in neither the pilot nor U1, of the per-image median
  row gap between the two edges): clean 1, noise_0.05 2, blur_2 2, blur_4 3 rows.
- Values unchanged: sigmoid(max logit / T_fit) (M2D) or P_MAX (B3D).

A first rule (move low-only columns up by the image's median row gap) was dropped after the geometry check, before
any planning run: low-only columns are mostly 1-3 columns beside the mirror's side edges, where the low-level
region stops well above the bottom corner (median 27 rows above the bottom-edge line on clean images), so that
rule put them 1-3 m beyond the mirror. Numbers: results/U1/geometry/geometry_check.md and
geometry_check_rule1_image_shift.md; figure: decoupled_geometry.png.

Remaining geometric assumptions (decoupling does not remove all geometric confounding):

1. The 0.5 edge is taken as the localization to hold fixed. It is itself wrong when the mask loses the mirror's
   lower part (under blur), and wrong by design for raised mirrors (the bottom edge is not on the floor; median
   +0.5 m at every level). Decoupling holds this error fixed; it does not correct it.
2. Lowering the level also carries vertical evidence: in some scenes the low-level edge is much closer to the true
   bottom edge than the 0.5 edge (coupled 0.05 better by > 0.25 m in 1/80, 4/78, 5/64, 8/18 floor-contact scenes
   for clean, noise_0.05, blur_2, blur_4; never worse by that much). Decoupling throws this away. So H1b as tested
   here is "extra columns at the 0.5 localization", and the coupled M2A@0.05 vs decoupled M2D@0.05 contrast
   measures what the vertical part adds (exploratory).
3. Low-only columns follow a line extended from the shared columns; far from the shared block this is an
   extrapolation, and in blur_4 a third of low-only columns use the fallback offset instead.
4. Low-only columns add lateral extent; whether that extent is real mirror or blur halo is not decided here.
5. Every column is dilated by the robot radius (0.15 m) and cells take the maximum value; faint columns never
   change a cell that a shared column reaches (unit test `test_decoupled_map_keeps_half_map_on_its_support`).

## Configuration

- Scenes: 200 validation scenes, a seeded random sample (seed 1207) within strata, pilot scenes excluded: 80
  floor-contact, 80 raised, 40 mirror-free (`results/U1/scenes.txt`). Validation has 149 / 116 / 235.
- Conditions: clean, noise_0.05, blur_2, blur_4 (declared failure condition).
- Methods (each at lambda in {0.3, 0.5, 1, 2, 3, 5, 10}): B3A@0.5, M2A@0.5, M1A@0.5 (also lambda 30, 100),
  B3D@0.05, M2D@0.05, M2A@0.05 (coupled, exploratory: the geometry contrast).
- References: B1 at 500 and 1000 steps; B0 (true segment) at every lambda. Both are condition independent.
- 500 steps; 1000-step runs: blur_2, M2A@0.5, B3D@0.05, M2D@0.05 at lambda 1, 3, 10.
- Everything else as in "Fixed elements": same logits, scenes, x_1, noise sequence and paired seeds for every
  method, condition and lambda.

## Outcomes and aggregation

- Eligible mirror scenes: has a mirror and the goal is not inside its footprint.
- Collision rate C and path excess E (path length minus B1's on the same scene and seed, same step count) are
  averaged per scene, then over scenes with weights that restore the validation mix of floor-contact and raised
  mirrors (149 : 116). Unweighted (sample, 80 : 80) and per-stratum values are reported beside them, to show how
  stratification moves the aggregate.
- Unnecessary detours: wide-detour rate on the 40 mirror-free scenes minus B1's.

## Pareto front and matched comparisons (fixed now)

- Points: (E, C) for each lambda, plus the lambda = 0 point (0, C_B1), which every guided method reaches exactly
  (lambda = 0 is B1 with the same seeds).
- Front: points sorted by E; a point is kept if its C is below that of every point with smaller E.
- Matched path length: C(E*) by linear interpolation between the two front points that bracket E*. Unavailable if
  E* exceeds the largest E on either front (no extrapolation). Budgets E* in {0.10, 0.25, 0.50} m; 0.25 m primary.
- Matched safety (exploratory): E at C* = C_B1 / 2, by the same interpolation, unavailable if either front never
  reaches C*.
- Bootstrap: 2000 replicates; scenes resampled with replacement within each stratum (the sample is stratified);
  the same resampled scenes for every method, lambda, condition and B1. In each replicate E, C, the fronts, the
  interpolation (and, where reported, the selection rule) are all recomputed.
- A comparison is reported as **unavailable** if its point estimate is unavailable or if it is unavailable in more
  than 5% of replicates. Otherwise: estimate, 95% percentile interval over the replicates where it is available,
  the share of replicates where it is available, and the bootstrap mean (the front is a non-linear estimator, so a
  gap between estimate and bootstrap mean signals bias).
- Two-sided bootstrap p = min(1, 2 * min(P*(diff <= 0), P*(diff >= 0))), with (count + 1) / (n + 1).

## Primary tests (validation; not a final held-out confirmation)

Four tests, Holm-corrected at family-wise 0.05; an unavailable test counts as p = 1 and keeps its place in the
family. Outcome: C_A(0.25 m) - C_B(0.25 m), negative = A safer at the same path budget.

| | hypothesis | condition | A | B |
|---|---|---|---|---|
| P1 | H1a, weighting at identical support | blur_2 | M2D@0.05 | B3D@0.05 |
| P2 | H1a | noise_0.05 | M2D@0.05 | B3D@0.05 |
| P3 | H1b, low-confidence columns at fixed 0.5 localization, weighting fixed | blur_2 | M2D@0.05 | M2A@0.5 |
| P4 | H1b | noise_0.05 | M2D@0.05 | M2A@0.5 |

Everything else is exploratory: other budgets and conditions, H1a at 0.5, M1A, the coupled contrast, strata,
selected configurations, matched safety, the 1000-step check and the mechanism analyses.

## Mechanism analyses (exploratory, fixed now)

On the B1 trajectories of each scene (the same 16 per scene for every method, so the fields are compared at
identical points), with g = gradient of sum_c w_c v_c with respect to the trajectory:

1. Weighting vs binary: per scene, the norm ratio ||g_M2|| / ||g_B3||, the cosine between g_M2 and g_B3, and the
   residual ||g_M2 - c g_B3|| / ||g_M2|| after the best scalar c. If the cosine is near 1 and the ratio is nearly
   constant across scenes, M2 is a rescaled B3 and its front should match B3's after reparametrizing lambda.
   Also the share of supported cells at the P_MAX cap and the distribution of p.
2. Confidence on false projections: on floor-contact scenes, mean p of columns whose floor point is > 0.5 m from
   the true segment vs <= 0.5 m, and the Spearman correlation of p with that distance.
3. Extra columns: the paired H1b difference per scene against the number of low-only columns.
4. Mirror location: M2A@0.05 (coupled) vs M2D@0.05 at matched path length.
5. Effective strength: distribution of ||g|| per method and condition, and of lambda * ||g|| at selected lambdas.
6. Detector uncertainty: per-scene paired collision difference against the share of true mirror pixels with
   0.05 < q < 0.95.

## Compute and memory (measured before launch)

One `run_e2` process: about 1.8 s per scene and configuration at 500 steps, peak resident memory 150 MB
(measured with /usr/bin/time on 12 U1 scenes, 3 methods). 194 runs of 200 scenes, about 19 CPU-hours; with 4
processes about 5 hours and about 0.7 GB of memory in total.

## Changes after the full U1 started (12:12, Dec 7)

- No change to runs, scenes, methods, lambdas, the primary tests or the matched-comparison procedure. All 194 runs
  finished at 18:44 with no failures.
- Analysis bugs found on the first partial results and fixed before any comparison was read: a table column named
  `aggregate` clashed with a pandas method; the selection rule crashed for a method with no finished runs.
- Mechanism analyses added after the results were seen (exploratory, labelled as such): the share of the decoupled
  0.05 field that comes from cells reached only by low-only columns, and the confidence and range error of shared vs
  low-only columns.
- `figures_u1.py` section 4 first counted goal-blocked mirror scenes and split ties unevenly (blur 4 has many scenes
  with uncertainty share 0); it now uses eligible scenes only and thirds by rank. Example-figure legends moved.
- At blur 4 every matched comparison at 0.25 m is unavailable: no method reaches 0.25 m of path excess there
  (largest 0.19 m), so by the rule fixed above these are reported as unavailable, not estimated.

# Paired comparisons, E2 main

**All intervals are unadjusted for multiple comparisons.** Scene-clustered paired bootstrap (10000 resamples of scenes, percentile 95% CI). 104 mirror scenes (goal not inside the footprint), 92 mirror-free scenes, 16 trajectories per scene, lambda = 1, 200 steps, detector seed 0. Differences are M2 minus the other method: negative collision differences favour M2. pp = percentage points. * = 95% CI excludes 0. Relative reduction = 1 - mean(M2) / mean(other). There are 6 comparisons x 6 metrics here and no correction (e.g. Bonferroni) is applied, so a * is evidence at the nominal 95% level for that single comparison only; treat * results near the CI edge with care.

## M2 versus each method

| comparison | collision (all), unadjusted 95% CI | relative reduction | floor contact | raised | path, mirror scenes (m) | path, no mirror (m) | wide detours, no mirror |
|---|---|---|---|---|---|---|---|
| M2 - B1 | -21.2 pp [-26.1, -16.5] * | 67% [53, 80] | -27.3 pp [-33.8, -21.1] * | -14.4 pp [-21.2, -7.7] * | +0.180 [+0.115, +0.254] * | +0.003 [-0.000, +0.006] | +0.2 pp [-0.2, +0.6] |
| M2 - B0 | +3.8 pp [+0.2, +7.6] * | -57% [-185, -3] | -2.0 pp [-6.5, +0.8] | +10.5 pp [+5.1, +16.8] * | +0.133 [+0.085, +0.187] * | +0.003 [-0.000, +0.006] | +0.2 pp [-0.2, +0.6] |
| M2 - B2 | +0.6 pp [-2.8, +4.3] | -6% [-57, 26] | +3.5 pp [+0.0, +8.9] | -2.7 pp [-7.9, +2.3] | -0.020 [-0.070, +0.023] | +0.003 [-0.000, +0.006] | +0.2 pp [-0.2, +0.6] |
| M2 - B3 | -1.0 pp [-3.1, +0.1] | 9% [-1, 28] | -2.0 pp [-5.9, +0.0] | +0.1 pp [+0.0, +0.4] | -0.011 [-0.039, +0.015] | +0.003 [-0.000, +0.006] | +0.2 pp [-0.2, +0.6] |
| M2 - M1 | -3.8 pp [-7.2, -1.2] * | 27% [10, 47] | -3.3 pp [-8.1, -0.1] * | -4.5 pp [-9.6, -1.0] * | +0.119 [+0.075, +0.173] * | +0.000 [-0.000, +0.000] | +0.0 pp [+0.0, +0.0] |
| M2 - M2zs | -6.0 pp [-11.4, -0.7] * | 36% [5, 61] | -8.5 pp [-15.7, -1.6] * | -3.2 pp [-11.1, +4.2] | +0.184 [+0.119, +0.254] * | +0.094 [+0.048, +0.141] * | +11.8 pp [+5.0, +18.2] * |

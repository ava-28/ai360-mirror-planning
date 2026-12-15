# E2_main

200 test scenes, 16 samples each, 200 steps, lambda = 1.0, temperature scale = 1.0. Scenes whose goal lies inside the mirror footprint are left out of the collision numbers.

| method | collision rate [95% CI] | floor contact | raised | path (mirror scenes) | path (no mirror) | wide detours (no mirror) | s / scene |
|---|---|---|---|---|---|---|---|
| B1 | 0.318 [0.266, 0.377] | 0.326 | 0.309 | 4.439 | 4.440 | 0.384 | 0.0 |
| B0 | 0.067 [0.029, 0.116] | 0.074 | 0.060 | 4.486 | 4.440 | 0.384 | 0.0 |
| B2 | 0.100 [0.054, 0.154] | 0.018 | 0.191 | 4.639 | 4.440 | 0.384 | 0.6 |
| B3 | 0.116 [0.066, 0.174] | 0.074 | 0.163 | 4.630 | 4.440 | 0.384 | 0.7 |
| M1 | 0.144 [0.087, 0.208] | 0.086 | 0.209 | 4.499 | 4.443 | 0.386 | 0.9 |
| M2 | 0.106 [0.057, 0.161] | 0.053 | 0.165 | 4.618 | 4.443 | 0.386 | 0.9 |
| M2zs | 0.166 [0.106, 0.231] | 0.139 | 0.196 | 4.434 | 4.349 | 0.268 | 3.1 |

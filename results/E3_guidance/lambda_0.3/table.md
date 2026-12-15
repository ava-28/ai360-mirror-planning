# lambda_0.3

100 test scenes, 16 samples each, 200 steps, lambda = 0.3, temperature scale = 1.0. Scenes whose goal lies inside the mirror footprint are left out of the collision numbers.

| method | collision rate [95% CI] | floor contact | raised | path (mirror scenes) | path (no mirror) | wide detours (no mirror) | s / scene |
|---|---|---|---|---|---|---|---|
| M2 | 0.090 [0.035, 0.164] | 0.000 | 0.180 | 4.520 | 4.442 | 0.388 | 1.2 |
| B3 | 0.092 [0.036, 0.166] | 0.000 | 0.185 | 4.528 | 4.441 | 0.385 | 0.9 |

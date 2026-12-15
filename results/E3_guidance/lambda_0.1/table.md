# lambda_0.1

100 test scenes, 16 samples each, 200 steps, lambda = 0.1, temperature scale = 1.0. Scenes whose goal lies inside the mirror footprint are left out of the collision numbers.

| method | collision rate [95% CI] | floor contact | raised | path (mirror scenes) | path (no mirror) | wide detours (no mirror) | s / scene |
|---|---|---|---|---|---|---|---|
| M2 | 0.121 [0.054, 0.203] | 0.010 | 0.233 | 4.464 | 4.441 | 0.387 | 1.1 |
| B3 | 0.129 [0.061, 0.211] | 0.010 | 0.247 | 4.474 | 4.441 | 0.385 | 0.8 |

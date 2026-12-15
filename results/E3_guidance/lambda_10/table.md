# lambda_10

100 test scenes, 16 samples each, 200 steps, lambda = 10.0, temperature scale = 1.0. Scenes whose goal lies inside the mirror footprint are left out of the collision numbers.

| method | collision rate [95% CI] | floor contact | raised | path (mirror scenes) | path (no mirror) | wide detours (no mirror) | s / scene |
|---|---|---|---|---|---|---|---|
| M2 | 0.055 [0.014, 0.110] | 0.003 | 0.107 | 5.306 | 4.454 | 0.401 | 1.1 |
| B3 | 0.056 [0.015, 0.111] | 0.003 | 0.110 | 5.458 | 4.441 | 0.385 | 0.8 |

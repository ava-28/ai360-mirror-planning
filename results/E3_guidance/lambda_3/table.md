# lambda_3

100 test scenes, 16 samples each, 200 steps, lambda = 3.0, temperature scale = 1.0. Scenes whose goal lies inside the mirror footprint are left out of the collision numbers.

| method | collision rate [95% CI] | floor contact | raised | path (mirror scenes) | path (no mirror) | wide detours (no mirror) | s / scene |
|---|---|---|---|---|---|---|---|
| M2 | 0.061 [0.018, 0.118] | 0.000 | 0.122 | 4.899 | 4.452 | 0.402 | 1.2 |
| B3 | 0.060 [0.016, 0.118] | 0.000 | 0.120 | 4.964 | 4.441 | 0.385 | 0.9 |

# scale_0.25

100 test scenes, 16 samples each, 200 steps, lambda = 1.0, temperature scale = 0.25. Scenes whose goal lies inside the mirror footprint are left out of the collision numbers.

| method | collision rate [95% CI] | floor contact | raised | path (mirror scenes) | path (no mirror) | wide detours (no mirror) | s / scene |
|---|---|---|---|---|---|---|---|
| M2 | 0.066 [0.020, 0.129] | 0.000 | 0.133 | 4.619 | 4.441 | 0.385 | 0.7 |

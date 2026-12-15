# scale_4

100 test scenes, 16 samples each, 200 steps, lambda = 1.0, temperature scale = 4.0. Scenes whose goal lies inside the mirror footprint are left out of the collision numbers.

| method | collision rate [95% CI] | floor contact | raised | path (mirror scenes) | path (no mirror) | wide detours (no mirror) | s / scene |
|---|---|---|---|---|---|---|---|
| M2 | 0.070 [0.011, 0.141] | 0.000 | 0.140 | 4.452 | 4.197 | 0.077 | 1.5 |

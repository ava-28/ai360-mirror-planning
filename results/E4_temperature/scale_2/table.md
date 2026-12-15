# scale_2

100 test scenes, 16 samples each, 200 steps, lambda = 1.0, temperature scale = 2.0. Scenes whose goal lies inside the mirror footprint are left out of the collision numbers.

| method | collision rate [95% CI] | floor contact | raised | path (mirror scenes) | path (no mirror) | wide detours (no mirror) | s / scene |
|---|---|---|---|---|---|---|---|
| M2 | 0.074 [0.018, 0.140] | 0.000 | 0.147 | 4.550 | 4.273 | 0.174 | 2.9 |

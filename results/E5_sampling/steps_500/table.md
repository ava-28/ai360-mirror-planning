# steps_500

100 test scenes, 16 samples each, 500 steps, lambda = 1.0, temperature scale = 1.0. Scenes whose goal lies inside the mirror footprint are left out of the collision numbers.

| method | collision rate [95% CI] | floor contact | raised | path (mirror scenes) | path (no mirror) | wide detours (no mirror) | s / scene |
|---|---|---|---|---|---|---|---|
| M2 | 0.070 [0.018, 0.139] | 0.000 | 0.140 | 4.601 | 4.527 | 0.415 | 2.5 |
| B2 | 0.109 [0.043, 0.184] | 0.033 | 0.185 | 4.658 | 4.527 | 0.414 | 1.8 |

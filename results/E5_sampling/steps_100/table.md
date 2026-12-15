# steps_100

100 test scenes, 16 samples each, 100 steps, lambda = 1.0, temperature scale = 1.0. Scenes whose goal lies inside the mirror footprint are left out of the collision numbers.

| method | collision rate [95% CI] | floor contact | raised | path (mirror scenes) | path (no mirror) | wide detours (no mirror) | s / scene |
|---|---|---|---|---|---|---|---|
| M2 | 0.062 [0.014, 0.121] | 0.000 | 0.125 | 5.407 | 5.034 | 0.398 | 0.5 |
| B2 | 0.086 [0.031, 0.153] | 0.000 | 0.172 | 5.483 | 5.033 | 0.395 | 0.4 |

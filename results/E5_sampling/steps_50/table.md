# steps_50

100 test scenes, 16 samples each, 50 steps, lambda = 1.0, temperature scale = 1.0. Scenes whose goal lies inside the mirror footprint are left out of the collision numbers.

| method | collision rate [95% CI] | floor contact | raised | path (mirror scenes) | path (no mirror) | wide detours (no mirror) | s / scene |
|---|---|---|---|---|---|---|---|
| M2 | 0.075 [0.024, 0.138] | 0.000 | 0.150 | 9.996 | 9.559 | 0.387 | 0.3 |
| B2 | 0.092 [0.036, 0.161] | 0.007 | 0.177 | 9.947 | 9.560 | 0.388 | 0.2 |

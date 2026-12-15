# steps_20

100 test scenes, 16 samples each, 20 steps, lambda = 1.0, temperature scale = 1.0. Scenes whose goal lies inside the mirror footprint are left out of the collision numbers.

| method | collision rate [95% CI] | floor contact | raised | path (mirror scenes) | path (no mirror) | wide detours (no mirror) | s / scene |
|---|---|---|---|---|---|---|---|
| M2 | 0.150 [0.091, 0.219] | 0.065 | 0.235 | 29.586 | 28.884 | 0.419 | 0.1 |
| B2 | 0.163 [0.099, 0.238] | 0.087 | 0.237 | 29.547 | 28.884 | 0.418 | 0.1 |

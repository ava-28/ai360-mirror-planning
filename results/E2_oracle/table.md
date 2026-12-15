# Oracle pipeline (first report)

200 test scenes with a mirror, 16 samples per scene, 200 Euler-Maruyama steps, lambda = 1.0. 8 scenes where the goal lies inside the mirror footprint are excluded.

| method | subset | scenes | collision rate | scenes with any collision | mean path length (m) | median clearance (m) |
|---|---|---|---|---|---|---|
| B1 | all | 192 | 0.332 [0.291, 0.375] | 0.745 | 4.442 | 0.436 |
| B1 | floor_contact | 106 | 0.324 | 0.755 | 4.436 | 0.436 |
| B1 | raised | 86 | 0.342 | 0.733 | 4.449 | 0.436 |
| B0 | all | 192 | 0.075 [0.044, 0.108] | 0.141 | 4.519 | 0.834 |
| B0 | floor_contact | 106 | 0.071 | 0.123 | 4.510 | 0.853 |
| B0 | raised | 86 | 0.079 | 0.163 | 4.531 | 0.828 |
| B2 | all | 192 | 0.098 [0.063, 0.137] | 0.234 | 4.723 | 0.876 |
| B2 | floor_contact | 106 | 0.027 | 0.066 | 4.785 | 0.916 |
| B2 | raised | 86 | 0.185 | 0.442 | 4.646 | 0.826 |

B2 occupancy map vs true footprint (cells with p > 0.5):

| subset | footprint covered | extra area (m^2) |
|---|---|---|
| floor contact | 0.885 | 0.318 |
| raised | 0.080 | 0.597 |

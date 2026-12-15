# Oracle pipeline (first report)

25 test scenes with a mirror, 16 samples per scene, 200 Euler-Maruyama steps, lambda = 1.0. 0 scenes where the goal lies inside the mirror footprint are excluded.

| method | subset | scenes | collision rate | scenes with any collision | mean path length (m) | median clearance (m) |
|---|---|---|---|---|---|---|
| B1 | all | 25 | 0.350 [0.240, 0.460] | 0.760 | 4.423 | 0.443 |
| B1 | floor_contact | 11 | 0.335 | 0.818 | 4.413 | 0.457 |
| B1 | raised | 14 | 0.362 | 0.714 | 4.431 | 0.336 |
| B0 | all | 25 | 0.055 [0.000, 0.145] | 0.120 | 4.529 | 0.958 |
| B0 | floor_contact | 11 | 0.000 | 0.000 | 4.462 | 1.042 |
| B0 | raised | 14 | 0.098 | 0.214 | 4.581 | 0.894 |
| B2 | all | 25 | 0.135 [0.030, 0.260] | 0.200 | 4.801 | 1.004 |
| B2 | floor_contact | 11 | 0.000 | 0.000 | 4.825 | 1.259 |
| B2 | raised | 14 | 0.241 | 0.357 | 4.781 | 0.815 |

B2 occupancy map vs true footprint (cells with p > 0.5):

| subset | footprint covered | extra area (m^2) |
|---|---|---|
| floor contact | 0.906 | 0.410 |
| raised | 0.079 | 0.610 |

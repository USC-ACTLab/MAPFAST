| Set | Method | Success | Runtime (min) | SoC ratio | Makespan ratio | Max sub-inst. | # Sub-inst. | Recomp. |
|---|---|---|---|---|---|---|---|---|
| test | No decomposition | 0.89 | 797.9 | 1.005 | 1.000 | 71.8 | 1.0 | 0.0 |
| test | Selector + random intermediate routing | 0.90 | 820.7 | 3.280 | 2.153 | 73.0 | 2.0 | 0.0 |
| test | Selector + ID | 0.66 | 1753.4 | 1.005 | 1.000 | 37.8 | 78.6 | 930.7 |
| test | Selector + ID, same-cost replan | 0.78 | 1153.6 | 1.004 | 1.000 | 23.1 | 80.1 | 508.7 |
| test | Selector + LayeredMAPF, static | 1.00 | 9.3 | 1.179 | 1.228 | 1.1 | 80.2 | 0.0 |
| test | Selector + LayeredMAPF, dynamic | 1.00 | 18.6 | 1.037 | 1.000 | 1.2 | 80.6 | 0.0 |
| test | Selector + PID (ours) | 0.78 | 1243.9 | 1.005 | 1.000 | 60.5 | 9.0 | 222.1 |
| test | Selector + PID+ (ours) | 0.89 | 810.8 | 1.005 | 1.000 | 73.2 | 1.4 | 0.5 |
| large | No decomposition | 0.27 | 378.9 | -- | -- | 350.0 | 1.0 | 0.0 |
| large | Selector + random intermediate routing | 0.28 | 374.2 | -- | -- | 375.9 | 2.0 | 0.0 |
| large | Selector + ID | 0.03 | 522.1 | -- | -- | 283.0 | 381.4 | 5602.7 |
| large | Selector + ID, same-cost replan | 0.01 | 468.4 | -- | -- | 250.0 | 384.6 | 4315.1 |
| large | Selector + LayeredMAPF, static | 0.81 | 138.2 | -- | -- | 28.8 | 304.1 | 0.0 |
| large | Selector + LayeredMAPF, dynamic | 0.84 | 141.1 | -- | -- | 28.3 | 320.4 | 0.0 |
| large | Selector + PID (ours) | 0.20 | 470.3 | -- | -- | 365.7 | 20.1 | 651.0 |
| large | Selector + PID+ (ours) | 0.29 | 411.2 | -- | -- | 375.0 | 1.0 | 0.0 |
| all | No decomposition | 0.82 | 1176.8 | 1.005 | 1.000 | 81.5 | 1.0 | 0.0 |
| all | Selector + random intermediate routing | 0.83 | 1195.0 | 3.280 | 2.153 | 83.9 | 2.0 | 0.0 |
| all | Selector + ID | 0.59 | 2275.5 | 1.005 | 1.000 | 39.2 | 113.6 | 1470.3 |
| all | Selector + ID, same-cost replan | 0.70 | 1622.0 | 1.004 | 1.000 | 23.5 | 113.2 | 922.3 |
| all | Selector + LayeredMAPF, static | 0.98 | 147.5 | 1.179 | 1.228 | 4.0 | 109.0 | 0.0 |
| all | Selector + LayeredMAPF, dynamic | 0.98 | 159.7 | 1.037 | 1.000 | 4.1 | 110.0 | 0.0 |
| all | Selector + PID (ours) | 0.71 | 1714.2 | 1.005 | 1.000 | 70.9 | 10.3 | 273.9 |
| all | Selector + PID+ (ours) | 0.82 | 1222.0 | 1.005 | 1.000 | 85.8 | 1.3 | 0.4 |

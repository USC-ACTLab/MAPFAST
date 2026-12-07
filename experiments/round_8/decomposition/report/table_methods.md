| Set | Method | Success | Runtime (min) | SoC ratio | Makespan ratio | Max sub-inst. | # Sub-inst. | Recomp. |
|---|---|---|---|---|---|---|---|---|
| test | Best single solver | 1.00 | 348.7 | 1.000 | -- | 80.2 | 1.0 | -- |
| test | Parallel portfolio (10 solvers) | 1.00 | 287.1 | 1.000 | -- | 80.3 | 1.0 | -- |
| test | Selector | 1.00 | 328.8 | 1.000 | -- | 80.2 | 1.0 | -- |
| test | No decomposition | 1.00 | 309.1 | 1.000 | 1.001 | 80.0 | 1.0 | 0.0 |
| test | Selector + random intermediate routing | 0.93 | 781.7 | 3.015 | 1.955 | 75.0 | 2.0 | 0.0 |
| test | Selector + ID | 0.89 | 1641.7 | 1.000 | 1.001 | 52.4 | 80.3 | 1861.7 |
| test | Selector + ID, same-cost replan | 0.90 | 1376.6 | 1.000 | 1.001 | 27.0 | 80.3 | 791.6 |
| test | Selector + LayeredMAPF, static | 1.00 | 28.9 | 1.621 | 2.285 | 1.2 | 80.0 | 0.0 |
| test | Selector + LayeredMAPF, dynamic | 1.00 | 51.4 | 1.054 | 1.010 | 1.2 | 80.0 | 0.0 |
| test | Selector + PID (ours) | 0.96 | 755.8 | 1.000 | 1.001 | 70.9 | 9.1 | 315.6 |
| test | Selector + PID+ (ours) | 1.00 | 314.9 | 1.000 | 1.001 | 80.0 | 1.1 | 2.4 |
| large | Best single solver | 0.00 | 1000.0 | -- | -- | -- | 1.0 | -- |
| large | Parallel portfolio (10 solvers) | 0.00 | 1000.0 | -- | -- | -- | 1.0 | -- |
| large | Selector | 0.00 | 1001.2 | -- | -- | -- | 1.0 | -- |
| large | No decomposition | 0.01 | 999.9 | -- | -- | 400.0 | 1.0 | 0.0 |
| large | Selector + random intermediate routing | 0.01 | 991.9 | -- | -- | 383.3 | 2.0 | 0.0 |
| large | Selector + ID | 0.00 | 1000.1 | -- | -- | -- | 378.8 | 3090.1 |
| large | Selector + ID, same-cost replan | 0.00 | 1000.2 | -- | -- | -- | 378.8 | 2150.8 |
| large | Selector + LayeredMAPF, static | 0.73 | 282.3 | -- | -- | 1.6 | 302.5 | 0.0 |
| large | Selector + LayeredMAPF, dynamic | 0.71 | 366.4 | -- | -- | 1.7 | 302.5 | 0.0 |
| large | Selector + PID (ours) | 0.01 | 999.8 | -- | -- | 299.0 | 27.5 | 412.1 |
| large | Selector + PID+ (ours) | 0.01 | 998.9 | -- | -- | 350.0 | 1.0 | 0.0 |
| all | Best single solver | 0.89 | 1348.7 | 1.000 | -- | 80.2 | 1.0 | -- |
| all | Parallel portfolio (10 solvers) | 0.89 | 1287.1 | 1.000 | -- | 80.3 | 1.0 | -- |
| all | Selector | 0.89 | 1330.0 | 1.000 | -- | 80.2 | 1.0 | -- |
| all | No decomposition | 0.89 | 1309.0 | 1.000 | 1.001 | 80.2 | 1.0 | 0.0 |
| all | Selector + random intermediate routing | 0.83 | 1773.6 | 3.015 | 1.955 | 75.6 | 2.0 | 0.0 |
| all | Selector + ID | 0.79 | 2641.8 | 1.000 | 1.001 | 52.4 | 112.6 | 1994.8 |
| all | Selector + ID, same-cost replan | 0.80 | 2376.8 | 1.000 | 1.001 | 27.0 | 112.6 | 938.8 |
| all | Selector + LayeredMAPF, static | 0.97 | 311.2 | 1.621 | 2.285 | 1.3 | 104.1 | 0.0 |
| all | Selector + LayeredMAPF, dynamic | 0.97 | 417.8 | 1.054 | 1.010 | 1.3 | 104.1 | 0.0 |
| all | Selector + PID (ours) | 0.85 | 1755.6 | 1.000 | 1.001 | 71.1 | 11.1 | 326.1 |
| all | Selector + PID+ (ours) | 0.89 | 1313.9 | 1.000 | 1.001 | 80.3 | 1.1 | 2.1 |

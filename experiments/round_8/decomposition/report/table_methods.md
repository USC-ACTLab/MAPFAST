| Set | Method | Success | Runtime (min) | SoC ratio | Makespan ratio | Max sub-inst. | # Sub-inst. | Recomp. |
|---|---|---|---|---|---|---|---|---|
| test | Best single solver | 1.00 | 348.7 | 1.000 | -- | 80.2 | 1.0 | -- |
| test | Parallel portfolio (10 solvers) | 1.00 | 287.1 | 1.000 | -- | 80.3 | 1.0 | -- |
| test | Selector | 1.00 | 327.9 | 1.000 | -- | 80.2 | 1.0 | -- |
| test | Selector + random intermediate routing | 0.83 | 1610.3 | 3.007 | 1.958 | 75.6 | 2.0 | 0.0 |
| test | Selector + ID | 0.78 | 2359.6 | 1.000 | 1.001 | 51.9 | 80.3 | 1607.5 |
| test | Selector + ID, same-cost replan | 0.90 | 1376.7 | 1.000 | 1.001 | 27.0 | 80.3 | 791.6 |
| test | Selector + LayeredMAPF, static | 1.00 | 33.4 | 1.596 | 2.227 | 1.2 | 79.9 | 0.0 |
| test | Selector + LayeredMAPF, dynamic | 1.00 | 51.4 | 1.053 | 1.011 | 1.2 | 80.0 | 0.0 |
| test | Selector + PID (ours) | 0.84 | 1660.5 | 1.000 | 1.001 | 69.7 | 9.1 | 267.9 |
| test | Selector + PID+ (ours) | 1.00 | 315.0 | 1.000 | 1.001 | 80.0 | 1.1 | 2.4 |
| large | Best single solver | 0.00 | 1000.0 | -- | -- | -- | 1.0 | -- |
| large | Parallel portfolio (10 solvers) | 0.00 | 1000.0 | -- | -- | -- | 1.0 | -- |
| large | Selector | 0.00 | 981.2 | -- | -- | -- | 1.0 | -- |
| large | Selector + random intermediate routing | 0.02 | 961.9 | -- | -- | 383.3 | 2.0 | 0.0 |
| large | Selector + ID | 0.00 | 975.1 | -- | -- | -- | 378.7 | 2552.1 |
| large | Selector + ID, same-cost replan | 0.00 | 1000.2 | -- | -- | -- | 378.8 | 2150.8 |
| large | Selector + LayeredMAPF, static | 0.73 | 281.9 | -- | -- | 1.7 | 301.0 | 0.0 |
| large | Selector + LayeredMAPF, dynamic | 0.71 | 366.4 | -- | -- | 1.7 | 302.5 | 0.0 |
| large | Selector + PID (ours) | 0.01 | 984.7 | -- | -- | 299.0 | 27.6 | 334.1 |
| large | Selector + PID+ (ours) | 0.01 | 998.9 | -- | -- | 350.0 | 1.0 | 0.0 |
| all | Best single solver | 0.89 | 1348.7 | 1.000 | -- | 80.2 | 1.0 | -- |
| all | Parallel portfolio (10 solvers) | 0.89 | 1287.1 | 1.000 | -- | 80.3 | 1.0 | -- |
| all | Selector | 0.89 | 1309.1 | 1.000 | -- | 80.2 | 1.0 | -- |
| all | Selector + random intermediate routing | 0.74 | 2572.2 | 3.007 | 1.958 | 76.3 | 2.0 | 0.0 |
| all | Selector + ID | 0.70 | 3334.7 | 1.000 | 1.001 | 51.9 | 112.5 | 1709.4 |
| all | Selector + ID, same-cost replan | 0.80 | 2376.9 | 1.000 | 1.001 | 27.0 | 112.6 | 938.8 |
| all | Selector + LayeredMAPF, static | 0.97 | 315.3 | 1.596 | 2.227 | 1.2 | 103.8 | 0.0 |
| all | Selector + LayeredMAPF, dynamic | 0.97 | 417.8 | 1.053 | 1.011 | 1.3 | 104.1 | 0.0 |
| all | Selector + PID (ours) | 0.75 | 2645.2 | 1.000 | 1.001 | 69.8 | 11.1 | 275.1 |
| all | Selector + PID+ (ours) | 0.89 | 1313.9 | 1.000 | 1.001 | 80.3 | 1.1 | 2.1 |

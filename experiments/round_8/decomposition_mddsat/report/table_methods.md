| Set | Method | Success | Runtime (min) | SoC ratio | Makespan ratio | Max sub-inst. | # Sub-inst. | Recomp. |
|---|---|---|---|---|---|---|---|---|
| test | Best single solver | 1.00 | 60.1 | 1.000 | -- | 67.4 | 1.0 | -- |
| test | Parallel portfolio (10 solvers) | 1.00 | 52.9 | 1.000 | -- | 67.1 | 1.0 | -- |
| test | No decomposition | 0.35 | 786.7 | 1.008 | 1.003 | 24.1 | 1.0 | 0.0 |
| test | Selector + ID | 0.31 | 823.8 | 1.006 | 1.003 | 12.1 | 67.1 | 229.9 |
| test | Selector + ID, same-cost replan | 0.38 | 719.9 | 1.004 | 1.003 | 5.2 | 67.1 | 125.2 |
| test | Selector + LayeredMAPF, dynamic | 0.99 | 19.2 | 1.037 | 1.009 | 1.1 | 66.7 | 0.0 |
| test | Selector + PID (ours) | 0.36 | 787.8 | 1.008 | 1.003 | 18.7 | 8.2 | 47.3 |
| test | Selector + PID+ (ours) | 0.36 | 766.8 | 1.008 | 1.002 | 20.7 | 3.8 | 4.2 |
| large | Best single solver | 0.00 | 375.0 | -- | -- | -- | 1.0 | -- |
| large | Parallel portfolio (10 solvers) | 0.00 | 375.0 | -- | -- | -- | 1.0 | -- |
| large | No decomposition | 0.00 | 375.0 | -- | -- | -- | 1.0 | 0.0 |
| large | Selector + ID | 0.00 | 375.0 | -- | -- | -- | 380.7 | 232.1 |
| large | Selector + ID, same-cost replan | 0.00 | 375.0 | -- | -- | -- | 380.7 | 222.7 |
| large | Selector + LayeredMAPF, dynamic | 0.73 | 132.9 | -- | -- | 1.5 | 310.6 | 0.0 |
| large | Selector + PID (ours) | 0.00 | 375.0 | -- | -- | -- | 19.7 | 0.0 |
| large | Selector + PID+ (ours) | 0.00 | 375.0 | -- | -- | -- | -- | 0.0 |
| all | Best single solver | 0.75 | 435.1 | 1.000 | -- | 67.4 | 1.0 | -- |
| all | Parallel portfolio (10 solvers) | 0.75 | 427.9 | 1.000 | -- | 67.1 | 1.0 | -- |
| all | No decomposition | 0.26 | 1161.7 | 1.008 | 1.003 | 24.1 | 1.0 | 0.0 |
| all | Selector + ID | 0.23 | 1198.8 | 1.006 | 1.003 | 12.1 | 145.5 | 230.4 |
| all | Selector + ID, same-cost replan | 0.29 | 1094.9 | 1.004 | 1.003 | 5.2 | 145.5 | 149.6 |
| all | Selector + LayeredMAPF, dynamic | 0.92 | 152.2 | 1.037 | 1.009 | 1.1 | 127.7 | 0.0 |
| all | Selector + PID (ours) | 0.27 | 1162.8 | 1.008 | 1.003 | 18.7 | 11.1 | 35.4 |
| all | Selector + PID+ (ours) | 0.27 | 1141.8 | 1.008 | 1.002 | 20.7 | 3.8 | 3.1 |

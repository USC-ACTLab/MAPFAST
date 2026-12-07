| Component | Variant | Success | Runtime (min) | Recomp. |
|---|---|---|---|---|
| Partitioning | Louvain (max modularity) | 0.72 | 482.4 | 280.5 |
| Partitioning | Stoer-Wagner min cut | 0.71 | 478.5 | 107.1 |
| Partitioning | Karger min cut | 0.71 | 478.5 | 107.6 |
| Partitioning | Connected components | 0.74 | 440.2 | 19.9 |
| Partitioning | Runtime-aware cuts | 0.74 | 439.9 | 23.9 |
| Edge weights | $P_{npc}$ | 0.72 | 482.4 | 280.5 |
| Edge weights | Calibrated $P_{npc}$ | 0.71 | 481.8 | 232.0 |
| Edge weights | Unweighted (ID-style) | 0.71 | 489.8 | 262.2 |
| Edge weights | Space only | 0.75 | 431.8 | 9.7 |
| Collision resolution | Merge | 0.72 | 482.4 | 280.5 |
| Collision resolution | Same-cost replan, then merge | 0.72 | 483.1 | 266.4 |
| Collision resolution | Randomized restart | 0.71 | 493.7 | 359.8 |
| One-agent paths | Shortest | 0.72 | 482.4 | 280.5 |
| One-agent paths | Conflict-avoiding | 0.72 | 484.2 | 270.2 |
| Whole-instance race | None | 0.72 | 482.4 | 280.5 |
| Whole-instance race | Race | 0.75 | 426.6 | 2.1 |
| Layered | Sequential | 0.94 | 93.3 | 0.0 |
| Layered | Parallel | 0.94 | 93.1 | 0.0 |
| Layered | Dynamic | 0.94 | 127.6 | 0.0 |

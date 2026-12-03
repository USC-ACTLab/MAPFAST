| Component | Variant | Success | Runtime (min) | Recomp. |
|---|---|---|---|---|
| Partitioning | Louvain (max modularity) | 0.62 | 618.6 | 228.8 |
| Partitioning | Stoer-Wagner min cut | 0.65 | 553.2 | 99.8 |
| Partitioning | Karger min cut | 0.62 | 596.6 | 93.7 |
| Partitioning | Connected components | 0.63 | 585.5 | 18.1 |
| Partitioning | Runtime-aware cuts | 0.74 | 439.9 | 23.9 |
| Edge weights | $P_{npc}$ | 0.62 | 618.6 | 228.8 |
| Edge weights | Unweighted (ID-style) | 0.61 | 620.5 | 235.6 |
| Edge weights | Space only | 0.65 | 550.1 | 7.9 |
| Collision resolution | Merge | 0.62 | 618.6 | 228.8 |
| Collision resolution | Same-cost replan, then merge | 0.72 | 483.1 | 266.4 |
| Collision resolution | Randomized restart | 0.60 | 641.6 | 322.2 |
| One-agent paths | Shortest | 0.62 | 618.6 | 228.8 |
| One-agent paths | Conflict-avoiding | 0.72 | 484.2 | 270.2 |
| Whole-instance race | None | 0.62 | 618.6 | 228.8 |
| Whole-instance race | Race | 0.75 | 426.6 | 2.1 |
| Layered | Sequential | 0.94 | 98.2 | 0.0 |
| Layered | Parallel | 0.94 | 103.0 | 0.0 |
| Layered | Dynamic | 0.94 | 127.6 | 0.0 |

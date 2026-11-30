# MAPFAST-GNN hyperparameter sweep (loss=runtime)

2 of 2 configurations finished, ranked by validation speedup over always using bcp2 (the test columns are only reported; with k-fold cross-validation, the folds' range is in brackets). Runtimes include the selector's own time on every instance where measured (`latency`). Validation: always bcp2 2875.7 min, perfect selector 2237.4 min.

| Rank | Configuration | Epoch | Networks | Val. speedup | Val. accuracy | Test speedup | Test accuracy | Test selector (min) | Latency |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `sage_h128_l4_lr0.001_ends_runtime` | 37 | 5 | 1.0248 (0.996–1.054) | 0.7417 | 1.0323 | 0.7638 | 18.1 | ends.json |
| 2 | `sage_h128_l4_lr0.001_paths_runtime` | 34 | 5 | 1.0051 (0.950–1.046) | 0.7349 | 1.0129 | 0.7565 | 22.6 | paths.json |

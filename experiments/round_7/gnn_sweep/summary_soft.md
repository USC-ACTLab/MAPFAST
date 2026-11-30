# MAPFAST-GNN hyperparameter sweep (loss=soft)

2 of 2 configurations finished, ranked by validation speedup over always using bcp2 (the test columns are only reported; with k-fold cross-validation, the folds' range is in brackets). Runtimes include the selector's own time on every instance where measured (`latency`). Validation: always bcp2 2875.7 min, perfect selector 2237.4 min.

| Rank | Configuration | Epoch | Networks | Val. speedup | Val. accuracy | Test speedup | Test accuracy | Test selector (min) | Latency |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `sage_h128_l4_lr0.001_ends_soft` | 17 | 5 | 1.0159 (1.004–1.050) | 0.7808 | 1.0083 | 0.7960 | 18.1 | ends.json |
| 2 | `sage_h128_l4_lr0.001_paths_soft` | 38 | 5 | 0.9940 (0.940–1.021) | 0.7899 | 0.9964 | 0.8057 | 22.6 | paths.json |

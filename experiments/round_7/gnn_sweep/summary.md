# MAPFAST-GNN hyperparameter sweep

8 of 8 configurations finished, ranked by validation speedup over always using bcp2 (the test columns are only reported; with k-fold cross-validation, the folds' range is in brackets). Runtimes include the selector's own time on every instance where measured (`latency`). Validation: always bcp2 2875.7 min, perfect selector 2237.4 min.

| Rank | Configuration | Epoch | Networks | Val. speedup | Val. accuracy | Test speedup | Test accuracy | Test selector (min) | Latency |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `sage_h128_l4_lr0.001_ends_runtime` | 37 | 5 | 1.0248 (0.996–1.054) | 0.7417 | 1.0323 | 0.7638 | 18.1 | ends.json |
| 2 | `sage_h128_l4_lr0.001_ends_soft` | 17 | 5 | 1.0159 (1.004–1.050) | 0.7808 | 1.0083 | 0.7960 | 18.1 | ends.json |
| 3 | `sage_h128_l4_lr0.001_paths_runtime` | 34 | 5 | 1.0051 (0.950–1.046) | 0.7349 | 1.0129 | 0.7565 | 22.6 | paths.json |
| 4 | `sage_h128_l4_lr0.001_paths_soft` | 38 | 5 | 0.9940 (0.940–1.021) | 0.7899 | 0.9964 | 0.8057 | 22.6 | paths.json |
| 5 | `sage_h128_l4_lr0.001_ends_ce` | 15 | 5 | 0.9937 (0.939–1.018) | 0.7884 | 1.0506 | 0.7978 | 18.1 | ends.json |
| 6 | `sage_h128_l4_lr0.001_ends_censored` | 31 | 5 | 0.9912 (0.962–1.036) | 0.7670 | 1.0083 | 0.7857 | 18.1 | ends.json |
| 7 | `sage_h128_l4_lr0.001_paths_ce` | 19 | 5 | 0.9800 (0.937–1.019) | 0.7904 | 1.0189 | 0.8009 | 22.6 | paths.json |
| 8 | `sage_h128_l4_lr0.001_paths_censored` | 32 | 5 | 0.9733 (0.954–1.005) | 0.7684 | 0.9938 | 0.7808 | 22.6 | paths.json |

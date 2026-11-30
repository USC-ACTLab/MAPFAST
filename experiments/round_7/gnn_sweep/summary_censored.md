# MAPFAST-GNN hyperparameter sweep (loss=censored)

2 of 2 configurations finished, ranked by validation speedup over always using bcp2 (the test columns are only reported; with k-fold cross-validation, the folds' range is in brackets). Runtimes include the selector's own time on every instance where measured (`latency`). Validation: always bcp2 2875.7 min, perfect selector 2237.4 min.

| Rank | Configuration | Epoch | Networks | Val. speedup | Val. accuracy | Test speedup | Test accuracy | Test selector (min) | Latency |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `sage_h128_l4_lr0.001_ends_censored` | 31 | 5 | 0.9912 (0.962–1.036) | 0.7670 | 1.0083 | 0.7857 | 18.1 | ends.json |
| 2 | `sage_h128_l4_lr0.001_paths_censored` | 32 | 5 | 0.9733 (0.954–1.005) | 0.7684 | 0.9938 | 0.7808 | 22.6 | paths.json |

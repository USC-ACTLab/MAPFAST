# MAPFAST-GNN hyperparameter sweep (loss=ce)

2 of 2 configurations finished, ranked by validation speedup over always using bcp2 (the test columns are only reported; with k-fold cross-validation, the folds' range is in brackets). Runtimes include the selector's own time on every instance where measured (`latency`). Validation: always bcp2 2875.7 min, perfect selector 2237.4 min.

| Rank | Configuration | Epoch | Networks | Val. speedup | Val. accuracy | Test speedup | Test accuracy | Test selector (min) | Latency |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `sage_h128_l4_lr0.001_ends_ce` | 15 | 5 | 0.9937 (0.939–1.018) | 0.7884 | 1.0506 | 0.7978 | 18.1 | ends.json |
| 2 | `sage_h128_l4_lr0.001_paths_ce` | 19 | 5 | 0.9800 (0.937–1.019) | 0.7904 | 1.0189 | 0.8009 | 22.6 | paths.json |

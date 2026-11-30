# MAPFAST-GNN hyperparameter sweep

1 of 8 configurations finished, ranked by validation speedup over always using bcp2 (the test columns are only reported; with k-fold cross-validation, the folds' range is in brackets). Runtimes include the selector's own time on every instance where measured (`latency`). Validation: always bcp2 2875.7 min, perfect selector 2237.4 min.

| Rank | Configuration | Epoch | Networks | Val. speedup | Val. accuracy | Test speedup | Test accuracy | Test selector (min) | Latency |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `sage_h128_l4_lr0.001_paths_runtime` | 27 | 5 | 0.8151 (0.787–0.840) | 0.7396 | 0.8408 | 0.7711 | 95.0 | unoptimized_paths.json |

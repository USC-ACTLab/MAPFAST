# MAPFAST-GNN hyperparameter sweep

1 of 8 configurations finished, ranked by validation speedup over always using bcp2 (the test columns are only reported; with k-fold cross-validation, the folds' range is in brackets). Runtimes include the selector's own time on every instance where measured (`latency`). Validation: always bcp2 2875.7 min, perfect selector 2237.4 min.

| Rank | Configuration | Epoch | Networks | Val. speedup | Val. accuracy | Test speedup | Test accuracy | Test selector (min) | Latency |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `tokens_h128_l4_lr0.001_ends_runtime` | 24 | 5 | 1.0045 (0.974–1.061) | 0.5187 | 1.0356 | 0.5452 | 17.4 | tokens.json |

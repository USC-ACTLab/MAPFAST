# MAPFAST-GNN hyperparameter sweep

1 of 8 configurations finished, ranked by validation speedup over always using bcp2 (the test columns are only reported; with k-fold cross-validation, the folds' range is in brackets). Runtimes include the selector's own time on every instance where measured (`latency`). Validation: always bcp2 2875.7 min, perfect selector 2237.4 min.

| Rank | Configuration | Epoch | Networks | Val. speedup | Val. accuracy | Test speedup | Test accuracy | Test selector (min) | Latency |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `sage_h64_l3_lr0.001_paths_runtime` | 32 | 1 | 1.0749 (1.058–1.114) | 0.7454 | 1.0455 | 0.7505 | 3.8 | small.json |

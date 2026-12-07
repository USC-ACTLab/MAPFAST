# Experiments

What changed between rounds (datasets, models, losses) and the results. Logs and graphs are in each round's folder.

| Folder | What |
| --- | --- |
| [round_0_pilot/](round_0_pilot/) | Pipeline check on the small `movingai_pilot/nine-solvers` dataset |
| [dataset_build/](dataset_build/) | Dataset builds from MAPF Benchmarking |
| [round_1/](round_1/) | MAPFAST vs MAPFASTv2, cross-entropy |
| [round_2/](round_2/) | Relative speed loss, best epoch, no SIPP, auxiliary outputs, Jev baseline |
| [round_3/](round_3/) | 300 s, up to 500 agents; MAPFAST-GNN |
| [round_4/](round_4/) | MAPFAST-GNN on full-resolution graphs with agent nodes, runtime loss |
| [round_5/](round_5/) | Ten solvers (bcp1, lazycbs), MAPFASTv2 retrained, MAPFAST-GNN with 5-fold cross-validation |
| [round_6/](round_6/) | MAPFAST-GNN without the fallback rule |
| [round_7/](round_7/) | MAPFAST-GNN losses (soft labels, censored runtime), folds grouped by scenario/map, faster inference |
| [round_8/](round_8/) | Independence detection (PID, PID+, ID, LayeredMAPF, routing) on top of the selector |
| [round_9/](round_9/) | MAPFAST and MAPFASTER baselines as their released code trains them |
| [round_10/](round_10/) | MAPFAST-GNN against a graph transformer and a token transformer |
| [round_11/](round_11/) | Selectors timed with their networks on a GPU, batched |
| [headroom/](headroom/) | Where the oracle saves time over always-bcp2 (`tools/headroom.py`) |
| [gnn_sweep/](gnn_sweep/) | MAPFAST-GNN hyperparameter sweeps, one folder per dataset |
| [gnn_sweep/gnn_architecture/](gnn_sweep/gnn_architecture/) | MAPFAST-GNN architecture figures: round 3's (image only) and the `paths` model's (TikZ source, `gen.py`) |

Datasets are `datasets/<benchmark>/<portfolio>/[<variant>/]`.

## Dataset: `movingai_10-200-agents_60s` (rounds 1–2)

- 22,205 instances, 10–200 agents, 60 s limit; 15,594 are solved by one of bcp2, cbs, cbsh2_rtc and reloc, and both portfolios keep exactly these.
- `four-solvers` (MAPFAST: bcp2, cbs, cbsh2_rtc, reloc) and `nine-solvers` (all nine; `eight-solvers` drops SIPP).
- bcp2 alone solves 15,569 of the 15,594.

## Round 1: MAPFAST vs MAPFASTv2, cross-entropy

Same 1,557 test instances for both.

| | Total runtime (min) | Always bcp2 | Oracle |
| --- | --- | --- | --- |
| MAPFAST | 93.8 | 75.0 | 73.0 |
| MAPFASTv2 (nine solvers) | 81.2 | 75.0 | 48.3 |

- **Both lose to always-bcp2:** 17–19 picks of solvers that time out cost about 15 min, more than any gains. Cross-entropy treats a 0.04 s loss like a 60 s timeout.
- **Little headroom:** a perfect four-solver selector saves 2 min; 22 of MAPFASTv2's 27 possible minutes come from SIPP, which is not optimal.
- Training always kept the last epoch; accuracy is misleading (always-bcp2 scores 88.5% / 72.3%).

## Round 2: relative speed loss, best epoch, no SIPP, auxiliary outputs, Jev

Changes from round 1 (same instances and split):

- **Loss:** 1 − expected relative speed score of the softmax; a solver scores (1 + fastest time) / (1 + its time), 0 if it fails.
- **Best epoch** by validation score is tested.
- **No SIPP:** MAPFASTv2 uses eight solvers.
- **Ablation:** with and without MAPFAST's auxiliary outputs (finish prediction, pairwise comparison).
- **Jev baseline** (TypeSafe AI's general-purpose model): zero-shot and with 20 training examples from the same map.

| | Total runtime (min) |
| --- | --- |
| Oracle (eight / four solvers) | 69.5 / 73.0 |
| Always bcp2 | 75.0 |
| MAPFAST, MAPFASTv2 | 75.0, 75.0 |
| MAPFAST_aux, MAPFASTv2_aux | 75.7, 76.9 |
| Jev, 20 examples (four / eight) | 82.1 / 79.8 |
| Jev, zero-shot (four / eight) | 424.8 / 383.7 |
| Best other single solver (cbsh2_rtc_chbp) | 372.8 |

- **MAPFAST and MAPFASTv2 always pick bcp2;** the loss is flat from epoch 0. Without SIPP a perfect selector saves only 5.5 of 75 min (7%); other solvers win on 289 instances by a median 0.04 s.
- **Auxiliary outputs** move away from bcp2 and lose time; their losses were still falling at 10 epochs.
- **Jev** with examples is close to bcp2 but behind every trained model; zero-shot is 5–6× slower than bcp2.

## Round 3: harder instances, MAPFAST-GNN

Changes:

- **Dataset `movingai_10-500-agents_300s`:** the round 1 benchmark's unsolved runs rerun at **300 s**, plus **250–500 agents**. Per scenario file and solver, larger agent counts are skipped after the first failure. Only 651 of the 7,403 new 250–500-agent instances are solved by any optimal solver. Portfolios: `four-solvers`, `eight-solvers`.
- **MAPFAST, MAPFASTv2** unchanged (cross-entropy); **MAPFAST_aux, MAPFASTv2_aux** trained for 15 epochs.
- **MAPFAST-GNN** (`models/gnn.py`), eight solvers, MAPFASTv2's split:

  ![MAPFAST-GNN architecture](gnn_sweep/gnn_architecture/gnn_architecture.png)

  - Input: the map as a grid graph (at most 64 × 64 blocks) with per-block features (free space, starts, goals, shortest-path cells, path overlap) and global ones (agents, density, path lengths).
  - **Regret loss:** expected seconds lost to the fastest solver; a timeout costs 300 s.
  - **Fallback:** keeps the default solver (bcp2) unless the top pick's probability passes a threshold tuned on validation.
  - Epochs, thresholds and configurations are chosen by validation speedup over always-bcp2. The sweep covers GCN/GraphSAGE/GIN, width 32–256, depth 2–8, two learning rates, cross-entropy or regret loss.
- **Jev** with 20 examples only.

Results (1,647 test instances, failures counted as 300 s):

| | Total runtime (min) | Non-bcp2 picks (right) |
| --- | --- | --- |
| Oracle (eight / four solvers) | 324.9 / 339.3 | 276 / 157 |
| Always bcp2 | 348.7 | |
| MAPFAST-GNN (GraphSAGE, width 64, depth 2, cross-entropy, threshold 0.5) | 355.3 | 16 (8) |
| Jev, 20 examples (four / eight) | 400.6 / 443.8 | 94 (53) / 182 (54) |
| MAPFASTv2, MAPFASTv2_aux | 423.1, 465.1 | 183 (51), 217 (55) |
| MAPFAST, MAPFAST_aux | 479.3, 431.5 | 176 (80), 160 (64) |
| Best other single solver (cbsh2_rtc_chbp) | 2,162.1 | |

- **Nothing beats always-bcp2.** On the test set the oracle saves only 7% (eight solvers) or 3% (four), far below the preliminary 21%.
- **MAPFAST/v2 no longer collapse to bcp2** (unlike round 2) but most of their non-bcp2 picks are wrong, and wrong picks at 300 s cost minutes each.
- **MAPFAST-GNN:** all 72 regret-loss configurations stay at always-bcp2 (speedup 1.000). The 72 cross-entropy ones reach validation speedups of 1.039–1.044 but test speedups of 0.94–1.02, so the selection by validation does not transfer; the selected one makes 16 non-bcp2 picks.

## Round 4: MAPFAST-GNN with agent nodes, runtime loss

Changes from round 3's MAPFAST-GNN (same dataset `movingai_10-500-agents_300s/eight-solvers` and split):

- **No coarsening:** a node per free cell (k = 1; up to 96,603 cells on orz900d).
- **Agent nodes:** one per agent, with edges to its start and goal cells, so that which start goes with which goal is kept; features: path length, detour (path / Manhattan distance) and how often other agents' paths visit its path. Cells: starts, goals, paths through them. Cells and agents are pooled separately; each kind of edge has its own weights.
- **Path edges (ablation):** `ends` joins agents to their start and goal only; `paths` also to every cell of their path, so agents whose paths meet are 2 hops apart (with `ends`, information travels one cell per layer).

  ![MAPFAST-GNN, paths](gnn_sweep/gnn_architecture/gnn_architecture_paths.png)

- **Runtime loss:** predicts each solver's log(1 + seconds) (a timeout only as a lower bound) and picks the fastest; the fallback rule leaves bcp2 only for a predicted speedup above a threshold tuned on validation. Cross-entropy is kept for comparison; the regret loss is dropped.
- **Sweep:** GraphSAGE/GIN, width 128, depth 4/8, `ends`/`paths`, runtime or cross-entropy loss (16 configurations); the best of each edge set is compared with always-bcp2, the oracles and round 3's models; no Jev.

Results (same 1,647 test instances):

| | Total runtime (min) | Test speedup over always-bcp2 |
| --- | --- | --- |
| Oracle (eight / four solvers) | 324.9 / 339.3 | 1.073 / 1.028 |
| Always bcp2 | 348.7 | 1 |
| MAPFAST-GNN `paths` (GraphSAGE, depth 4, runtime loss, threshold 0.25) | 351.5 | 0.992 |
| MAPFAST-GNN round 3 | 355.3 | 0.981 |
| MAPFAST-GNN `ends` (GraphSAGE, depth 4, runtime loss, threshold 0) | 356.4 | 0.978 |
| MAPFAST (round 3) | 479.3 | 0.728 |

- **Still nothing beats always-bcp2.** `paths` is the closest model so far (2.8 min behind), but the gaps between the GNNs are a few minutes, within what the choice of configuration changes.
- **Selection by validation is noise:** all 16 configurations reach validation speedups of 1.010–1.042 but test speedups of 0.913–1.003 (mean 0.977); across configurations, validation and test speedup are uncorrelated (r = −0.04). Choosing the epoch and threshold among 200 combinations on 1,646 validation instances fits that set's noise. The validation set also has more headroom (oracle 1.116× bcp2, test 1.073×).
- Averaged over configurations, the runtime loss beats cross-entropy (test 0.982 vs 0.971), `paths` beats `ends` (0.981 vs 0.973) and GraphSAGE beats GIN (0.980 vs 0.974); depth 8 is no better than 4.

## Round 5: ten solvers, MAPFASTv2 retrained, k-fold cross-validation

Changes from round 4 (same instances and test set):

- **Ten solvers:** `movingai_10-500-agents_300s/ten-solvers` is `eight-solvers` plus bcp1 and lazycbs (benchmarked on the same instances at 300 s).
- **MAPFAST-GNN with 5-fold cross-validation** over the training and validation instances: the epoch and threshold are chosen on all out-of-fold predictions (about 15,200 instances instead of 1,646), and the test picks average the five networks. Only GraphSAGE, depth 4 (`ends`/`paths`, runtime or cross-entropy loss: 4 configurations).
- **CNN baselines:** MAPFASTv2 and MAPFASTv2_aux (15 epochs) retrained on ten solvers; MAPFAST and MAPFAST_aux are round 3's (their four-solver dataset is unchanged); round 4's `paths` model as the GNN reference. No Jev.

Results (same 1,647 test instances):

| | Total runtime (min) | Test speedup over always-bcp2 | Non-bcp2 picks (fastest) |
| --- | --- | --- | --- |
| Oracle (ten / eight / four solvers) | 287.1 / 324.9 / 339.3 | 1.215 / 1.073 / 1.028 | |
| MAPFAST-GNN `paths` (runtime loss, threshold 0) | 319.7 | 1.091 | 228 (66), lazycbs 75 (41) |
| MAPFAST-GNN `ends` (runtime loss, threshold 0.25) | 322.2 | 1.082 | 67 (37), lazycbs 54 (35) |
| Always bcp2 | 348.7 | 1 | |
| MAPFAST-GNN round 4 (`paths`, eight solvers) | 351.5 | 0.992 | 22 (7) |
| MAPFASTv2, MAPFASTv2_aux | 368.5, 435.2 | 0.946, 0.801 | 269 (96), 237 (76) |
| MAPFAST, MAPFAST_aux (round 3) | 479.3, 431.5 | 0.728, 0.808 | 176 (80), 160 (64) |

- **MAPFAST-GNN beats always-bcp2 for the first time**, by 8–9%, taking 43–47% of the oracle's savings; all four configurations do (test 1.071–1.091).
- **The gain is mostly lazycbs.** It adds the headroom (ten-solver oracle 37.8 min below the eight-solver one) and its wins are predictable: open maps (empty-16/32/48, random-32/64-10) at 100–200 agents. Four fifths of `ends`'s non-bcp2 picks are lazycbs; the two GNNs agree on 51 of their 54/75 lazycbs picks. bcp1 is fastest on 48 test instances but no model exploits it.
- **Cross-validated selection transfers:** pooled out-of-fold speedups (1.072–1.095) match test (1.071–1.091) and every fold of every configuration beats bcp2 (1.041–1.156), unlike round 4's single validation set. This is confounded with the larger headroom (validation oracle 1.285×, round 4 1.116×).
- **MAPFASTv2 improves (423.1 → 368.5)** by also picking lazycbs (52, 38 fastest) but still loses on its 215 cbsh2_rtc_ch/chbp picks (57 fastest).

## Round 6: MAPFAST-GNN without the fallback rule

Change from round 5: always pick the top output (threshold 0) instead of keeping bcp2 unless the top pick wins by a validated margin. The fallback only affects selection and test picks, so round 5's networks are reused (`train_gnn.py --no-fallback` on their per-fold outputs) and only the epoch is reselected. Round 5's `paths` model already chose threshold 0, so only `ends` (0.25) and the cross-entropy configurations can change.

Results: _to fill in_.

## Round 7: losses, grouped folds, faster inference

Changes from round 5 (same `ten-solvers` dataset, split and 5 folds):

- **Losses**, each with `ends` and `paths` (8 configurations):
  - `soft`: cross-entropy against soft labels ∝ (1 + seconds)^−10, so near-ties (most wins are < 0.05 s, within timing noise) share the label instead of flipping it.
  - `censored` (Tobit): Gaussian likelihood of log(1 + seconds) with a predicted spread per solver; a timeout counts as P(> 300 s). Picks the lowest expected seconds capped at 300 s, so a solver that may time out is ranked by its expected cost.
  - `runtime` (round 5's) and `ce` as controls.
- **No fallback rule:** a pick is always the model's top output; it picks bcp2 only when it ranks bcp2 first. Validation only chooses the epoch and configuration.
- **Grouped folds:** random instance splits put other agent counts of the same scenario file (sharing their first agents) and the same maps in training. `paths`/`runtime` is retrained with folds grouped by scenario file and by map; its out-of-fold speedup estimates the gain on unseen scenarios and maps.
- **Selection time counts.** Every model's total runtime now includes its selector's wall-clock time on every instance: reading the map and scenario, shortest paths, features (the CNN: its image) and every network of the ensemble, plus start-up spread over the instances. `tools/latency.py` times it like the solver benchmark (12 instances at once on 12 cores, one thread each), so the solver runs need not be repeated. Rounds 1–6 left it out.
  - **Networks:** the test picks of all five fold networks or of the first only (one forward pass; the out-of-fold validation is already single-network).
- **Faster inference, same predictions:**
  - Shortest paths by breadth-first search in scipy instead of A* in Python (graphs rebuilt: ties between equal paths differ).
  - Cells further than depth + 1 hops from every start, goal and path cell are left out: with mean aggregation they all have the same embedding, which the pooling adds back (closer to a float64 run than before: 9e-6 vs 2e-4).
  - Each relation's weights only on the (relation, node) pairs that exist, via one sparse product and in-place sums, instead of a dense buffer of 7 × nodes rows.

  Selection time of one instance on a local CPU, one thread, `paths` edges (seconds: graph + networks):

  | Instance | Round 5 (5 networks) | Now (5 networks) | Now (1 network) |
  | --- | --- | --- | --- |
  | orz900d, 10 agents | 0.75 + 14.82 | 0.05 + 0.97 | 0.05 + 0.19 |
  | Berlin_1_256, 50 agents | 0.17 + 6.34 | 0.04 + 1.04 | 0.04 + 0.21 |
  | den520d, 300 agents | 1.15 + 3.48 | 0.13 + 1.23 | 0.13 + 0.25 |
  | Berlin_1_256, 500 agents | 2.03 + 7.67 | 0.40 + 2.29 | 0.40 + 0.46 |
  | warehouse-20-40-10-2-2, 300 agents | 0.15 + 4.94 | 0.16 + 1.86 | 0.16 + 0.37 |
  | orz900d, 200 agents | 16.28 + 21.60 | 0.36 + 5.11 | 0.36 + 1.02 |

  Round 5's selector took 5–38 s on such instances, so its saving over always-bcp2 (29 min on the test set) may not survive counting it.
- **Smaller network:** `paths`/`runtime` at width 64, depth 3 (about a fifth of the dense compute).
- **Unoptimized against optimized:** round 5's `paths`/`runtime` model with round 5's pipeline (timed from commit `1c0f1b91f`), the same configuration retrained with the new one, and the small network, each with five networks or one; MAPFASTv2 with its CNN's time.

Results: _to fill in_.

## Round 8: independence detection

New: solve an instance as groups of agents, each group by the selector's pick, merging groups whose plans conflict until they are independent (`tools/decompose.py`); runtimes are wall clock including decomposition and selection, 12 solvers at once, 300 s.

- **Selector:** round 7's small `paths`/`runtime` network, first fold only (epoch 32), retrained to save its weights (`train_gnn.py --save-networks --fold 1`).
- **Instances:** the 1,647 test instances plus 200 instances of 250–500 agents that no solver solved (stratified by map); ablations and calibration on 300 of them.
- **Methods:** no decomposition (bcp2; the selector); Standley's simple ID (one merge at a time); LayeredMAPF (reimplemented: static-obstacle mode, levels compressed, no cluster bi-partitioning); random intermediate routing; PID (ours): groups from Louvain communities of the agents' naive collision graph (expected conflicts of uniformly random shortest paths, edges with probability < 0.01 dropped), every disjoint conflicting pair merged at once.
- **Ablations:** Stoer–Wagner or Karger minimum cuts (at most 1 expected conflict cut in all), components only, a randomized restart before merging, groups from shared cells or conflicts of the shortest paths (no probabilities), LayeredMAPF's levels solved at once.
- **Bounded-suboptimal comparison** (`round8.sh ecbs`, `decomposition_ecbs/`): every method (incl. PID+, full ID, dynamic LayeredMAPF) with ECBS (w = 1.5) on every group, plus ECBS on the whole instance. Prioritized SIPP cannot be compared: libMultiRobotPlanning's `mapf_prioritized_sipp` allows swap conflicts (42–75 per 100–150-agent instance), so its plans are not valid MAPF solutions, and its benchmark "solves" (round 1's MAPFASTv2 with SIPP) overstate it.
- **MDD-SAT comparison** (`round8.sh mddsat`, `decomposition_mddsat/`, ablation instances): MDD-SAT alone, ID (simple and full), dynamic LayeredMAPF, PID and PID+ with MDD-SAT (`reloc`, reLOC's `mdd` encoding) on every group, after Surynek et al.'s ID + MDD-SAT. reLOC also forbids following an agent, so its SoC can exceed the usual optimum (95 vs 81 on empty-8-8, 20 agents), and decompositions whose one-agent groups follow others can score lower than MDD-SAT alone.
- **Improvements** (`round8.sh improve`): PID+ = PID with conflict-avoiding one-agent paths (least expected conflicts in the MDD), Standley's same-cost replanning of one-agent groups before merging, and a race against the selector's pick on the whole instance (one of the 12 cores; the first solution wins; the winner is recorded, since a whole-instance win is no win for decomposition). Ablations: each component, runtime-aware cuts (split while the selector's predicted time of the slowest group falls), calibrated probabilities (isotonic fit on the calibration). New baselines: Standley's full ID (same-cost replan), LayeredMAPF's dynamic mode for its one-agent sub-instances (space-time A*), and a parallel portfolio of all ten solvers (benchmarked minimum). The selector is also checked on PID's sub-instances against every solver (60 s).
- **Calibration:** naive collision probability of pairs of PID's groups (up to 8 agents) against conflicts between 100 uniformly random solutions (rejection sampling), or 20 from CBSH2-RTC with the agents in random order.

Results (final 2026-12-07, after `round8.sh finish` and `full`; `decomposition/report/`; whole-instance rows use benchmarked seconds, the methods live seconds, which ran a median 0.75× the benchmark's for the same solver):

| Method (test set, 1,647) | Success | Total min | SoC ratio | Largest group / agents |
| --- | --- | --- | --- | --- |
| Always bcp2 / portfolio / selector (benchmarked) | 1.00 | 348.7 / 287.1 / 328.8 | 1 | 80.2 |
| Selector's pick, live (no decomposition) | 1.00 (1,641) | 309.1 | 1 | 80 |
| ID / ID, same-cost replan | 0.89 / 0.90 | 1,642 / 1,377 | 1 | 52 / 27 |
| PID / PID+ | 0.96 / 1.00 (1,640) | 756 / 314.9 | 1 | 71 / 80 |
| LayeredMAPF static / dynamic | 1.00 | 28.9 / 51.4 | 1.62 / 1.05 | 1.2 |
| Random intermediate routing | 0.93 | 782 | 3.02 | 75 |

- Large instances: only LayeredMAPF solves them (73.5% static, 71.5% dynamic); optimal methods ≤ 2 of 200.
- PID+ = no decomposition: same speedup over bcp2 (1.03×) and solves as many (1,642 of 1,847); its race was won by the whole-instance solve on 1,625 of 1,642, decomposition 17.
- Selector on 882 of PID's groups (60 s): accuracy 0.40 (full 5-network selector 0.43) vs always-bcp2 0.63, 2,859 / 2,822 s vs 2,280 s (oracle 1,990): it does not transfer to sub-instances.
- Calibration (1,600 pairs): uniform-sampled pairs r = 0.95, MAE 0.05; solver-sampled r = 0.66, MAE 0.21; by family r 0.53 (city) – 0.85 (empty). Calibrated probabilities (`pid_corrected`) do not help: 0.71 vs 0.72 solved on the ablation instances.
- MDD-SAT on every group (ablation instances): MDD-SAT alone 0.26, ID 0.23 / 0.29 (same-cost replan), PID+ 0.27, dynamic LayeredMAPF 0.92; bcp2 alone 0.75.
- ECBS (w = 1.5) is partial (each method on ~870–930 of 1,847 instances; the tasks hit the 8 h limit): resubmit `round8.sh ecbs` to resume. Best single solver + ID (`round8.sh bcp2id`: ID with bcp2 on every group) not run yet.

## Round 9: MAPFAST and MAPFASTER as released

- Baselines exactly as their repositories train them (code, not paper, where they differ), selector time counted. Portfolio ablation: each on its original four solvers (`four-solvers/`) and on our ten (`ten-solvers/`); same instances and split.
  - **MAPFAST** (`<portfolio>/mapfast`): stretched 320 × 320 images (0–255), all three heads, batch 16, 10 epochs, Adam 0.001, no augmentation, last epoch.
  - **MAPFASTER** (`<portfolio>/mapfaster`, `utils.MAPFASTER`): longest side to 320 (nearest) and padded, ImageNet normalization, cross-entropy, batch 64, fastai `fit_one_cycle(9, 0.001)` (AdamW 0.9/0.99, weight decay 0.01), early stopping on validation loss (Δ 0.01, patience 2), last epoch.

## Round 10: transformers

Round 7's validation choice (h128, l4, `ends`, runtime loss, 5 folds, selector time counted) with only the network changed:
- **Graph transformer** (`kind=transformer`): each layer attends over the same relational neighbours (Shi et al., 2021; relation embeddings as edge features, 4 heads) instead of GraphSAGE's per-relation means.
- **Token transformer** (`kind=tokens`, ablation of message passing): a standard pre-norm encoder over map-patch tokens (at most 32 × 32 squares: free fraction, starts, goals, path visits) and agent tokens (the GNN's agent features), each with its position; same pooling and head. Graphs now store cell coordinates.

## Round 11: GPU inference

Round 7's full and small selectors and the CNN timed again (`latency.py --device cuda`): 12 workers read and encode as before; one GPU process runs the networks on the instances whose encodings are ready (up to 12 at once), and each instance's time includes its wait for the batch. Picks are unchanged (batched outputs equal single ones to 3e-7); round 7's folds are rescored with the new times.

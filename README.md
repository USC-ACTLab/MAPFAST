# MAPFAST

Picks the fastest Multi-Agent Path Finding (MAPF) solver for a problem instance. A CNN reads an image of the map with each agent's shortest path drawn on it and predicts which solver in a portfolio will finish first. Based on:

> Jingyao Ren, Vikraman Sathiyanarayanan, Eric Ewing, Baskin Senbaslar and Nora Ayanian. "MAPFAST: A Deep Algorithm Selector for Multi Agent Path Finding using Shortest Path Embeddings." In *Proceedings of the 20th International Conference on Autonomous Agents and Multiagent Systems (AAMAS 2021)*, pp. 1055–1062. [arXiv:2102.12461](https://arxiv.org/abs/2102.12461)

| Selector | Model and solver portfolio |
|---|---|
| MAPFAST | The paper's CNN, on `bcp2`, `cbs`, `cbsh2_rtc`, `reloc` (its BCP, CBS, CBSH and SAT) |
| MAPFASTv2 | The same network, on every solver below but `mapf_prioritized_sipp` |
| MAPFAST-GNN | A graph neural network on the map's free cells and the agents (linked to their start, goal and shortest-path cells), predicting each solver's runtime; MAPFASTv2's portfolio |
| MAPFASTER | Baseline: the CNN of Alkazzi et al., "MAPFASTER: A Faster and Simpler take on Multi-Agent Path Finding Algorithm Selection," IROS 2022 ([code](https://github.com/jeanmarcalkazzi/mapfaster)), trained as its code does; MAPFASTv2's portfolio |
| Baseline | a general-purpose model, TypeSafe AI's [Jev](https://docs.typesafe.ai/), given the same choice |

The solvers come from these libraries, built and benchmarked by the MAPF Benchmarking repository (all forks with small changes):

| Solvers | Library |
|---|---|
| `cbs`, `ecbs` (and `mapf_prioritized_sipp`, left out of MAPFASTv2) | [libMultiRobotPlanning](https://github.com/whoenig/libMultiRobotPlanning) (W. Hönig), [fork](https://github.com/mcapoor/libMultiRobotPlanning) |
| `cbsh2_rtc`, `cbsh2_rtc_ch`, `cbsh2_rtc_bp`, `cbsh2_rtc_chbp` | [CBSH2-RTC-CHBP](https://github.com/bshen95/CBSH2-RTC-CHBP) (B. Shen et al.), [fork](https://github.com/mcapoor/CBSH2-RTC-CHBP) |
| `bcp1` | [BCP-MAPF](https://github.com/ed-lam/bcp-mapf) (E. Lam, P. Le Bodic, D. Harabor, P. J. Stuckey; SCIP and Gurobi), [fork](https://github.com/mcapoor/bcp1) |
| `bcp2` | [BCP2-MAPF](https://github.com/ed-lam/bcp2-mapf) (E. Lam; needs Gurobi), [fork](https://github.com/mcapoor/bcp2-mapf) |
| `lazycbs` | [Lazy CBS](https://github.com/gkgange/lazycbs) (G. Gange, D. Harabor, P. J. Stuckey), [fork](https://github.com/mcapoor/lazycbs) |
| `reloc` | [reLOC](https://github.com/surynek/reLOC) (P. Surynek), [fork](https://github.com/mcapoor/reLOC) |

The problem instances are the [MovingAI MAPF benchmarks](https://movingai.com/benchmarks/mapf.html). All solvers return optimal solutions except `ecbs` (bounded-suboptimal) and `mapf_prioritized_sipp` (neither optimal nor complete).

**Independence detection** (`tools/decompose.py`) splits an instance into groups of agents solved in parallel, each by the selector's pick, merging groups whose solutions collide until they are independent; the groups come from the agents' naive collision probabilities (their shortest paths' multi-valued decision diagrams). Baselines, reimplemented:

> Trevor Standley. "Finding Optimal Solutions to Cooperative Pathfinding Problems." *AAAI 2010* (simple independence detection).
>
> Zhuo Yao, Wei Wang and Yueri Cai. "LayeredMAPF: a decomposition of MAPF instance to reduce solving costs." [arXiv:2404.12773](https://arxiv.org/abs/2404.12773) ([code](https://github.com/JoeYao-bit/LayeredMAPF), MIT).

Partitions use NetworkX's Louvain communities (Blondel et al., 2008) and Stoer–Wagner minimum cut (Stoer and Wagner, 1997), and Karger's (1993) random contraction.

Results and the history of each experiment are in [experiments/EXPERIMENTS.md](experiments/EXPERIMENTS.md).

## Layout

| Folder | Contents |
|---|---|
| `models/` | `MAPFAST.py` and `utils.py` (model), `main.py` (train/test), `jev_baseline.py` (Jev baseline), `gnn.py` and `train_gnn.py` (GNN selector) |
| `tools/` | `benchmark_dataset.py`, `derive_dataset.py` (build datasets), `build_graphs.py` (GNN graphs), `plots.py` (evaluate), `latency.py` (a selector's time per instance, GNN or CNN, counted in every total runtime), `selector.py` (a saved GNN picking solvers for groups of agents), `decompose.py`, `decomposition_experiment.py`, `decomposition_report.py` (independence detection, its experiments and tables), `headroom.py` (where the oracle saves time over the best single solver), `movingai.py` (MovingAI files and instance names) |
| `scripts/` | Slurm jobs: `generate_benchmark.sh`, `train.sh`, `compare.sh`, `sweep_gnn.sh` |
| `datasets/` | `<benchmark>/<portfolio>/[<variant>/]`, e.g. `movingai_10-500-agents_300s/ten-solvers/gnn`: `config.json`, solver times, agents, maps and images |
| `experiments/` | Logs, graphs and predictions of each round |

Run everything from this folder.

## Usage

1. **Build the datasets** (needs the MAPF Benchmarking repository set up on the cluster, at `$BENCH`, default `~/MAPF-Benchmarking`). This benchmarks every solver on every map (up to 500 agents, 300 s limit) as a MAPF Benchmarking experiment, then writes `datasets/<experiment>/four-solvers` and `ten-solvers`:
   ```bash
   ./scripts/generate_benchmark.sh movingai_10-500-agents_300s
   ```
2. **Make variants** without re-rendering the images, e.g. dropping a solver or adding the auxiliary outputs:
   ```bash
   python tools/derive_dataset.py datasets/movingai_10-500-agents_300s/ten-solvers --name movingai_10-500-agents_300s/ten-solvers/aux --aux
   ```
3. **Train, test and compare.** This submits one training job per model, the Jev baselines (needs `TYPESAFE_API_KEY`) and a comparison plot, all written to `experiments/round_N/`:
   ```bash
   ./scripts/sweep_gnn.sh datasets/movingai_10-500-agents_300s/ten-solvers     # MAPFAST-GNN, once
   TRAIN_TIME=24:00:00 OUT=experiments/round_3 ./scripts/compare.sh MAPFAST=datasets/movingai_10-500-agents_300s/four-solvers \
       MAPFASTv2=datasets/movingai_10-500-agents_300s/ten-solvers MAPFAST-GNN=@datasets/movingai_10-500-agents_300s/ten-solvers/gnn
   ```
   - `scripts/train.sh` creates the Python environment (`pytorch.venvsource/`) on its first run.
   - To run one model by hand: `python models/main.py -C <dataset>` to train, add `-T 0` to test, then `python tools/plots.py -C <dataset>`.

4. **Independence detection** (needs a network saved by `train_gnn.py --save-networks`; see `experiments/round_8/round8.sh`):
   ```bash
   python tools/decomposition_experiment.py instances OUT --dataset datasets/movingai_10-500-agents_300s/ten-solvers --results RESULTS.csv
   python tools/decomposition_experiment.py run OUT --selector NETWORK.pt --epoch 32 --results RESULTS.csv --shard 0 --shards 40
   python tools/decomposition_experiment.py calibrate OUT --policy cbsh2_rtc_chbp
   python tools/decomposition_experiment.py merge OUT && python tools/decomposition_report.py OUT --benchmark RESULTS.csv
   ```

## Notes

- **Configs:** each dataset's `config.json` sets its solver portfolio, the outputs and the time limit. Paths in it are relative to the dataset folder.
- **Auxiliary outputs:** the original authors report that MAPFAST's auxiliary outputs (finish prediction, pairwise comparison) do not help (MAPFASTER, IROS 2022; "No Panacea in Planning").

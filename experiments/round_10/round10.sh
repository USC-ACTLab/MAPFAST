#!/bin/bash
# Round 10 (see experiments/EXPERIMENTS.md): MAPFAST-GNN against transformers, as round 7's best configuration
# (h128, l4, paths, runtime loss, 5 folds) with only the network changed: graph transformer layers (attention over the
# same relational neighbours) and a token transformer (map patches and agents, no message passing). From MAPFAST on
# the cluster:
#   mkdir -p experiments/round_10/logs && bash experiments/round_10/round10.sh
set -eo pipefail
cd ~/MAPFASTv2
D=datasets/movingai_10-500-agents_300s/ten-solvers
R=experiments/round_10
LOGS=$R/logs
BENCH=~/MAPF-Benchmarking
BEST=sage_h128_l4_lr0.001_paths_runtime
mkdir -p $LOGS $R/latency
source pytorch.venvsource/bin/activate
log() { echo -o "$LOGS/$1" -e "$LOGS/${1%.out}.err"; }

# the graphs again, now with cell coordinates (the tokens' positions; round 7's build took 30 s)
GRAPHS=$(sbatch --parsable -J round10_graphs $(log %x_%j.out) --cpus-per-task=4 --mem=8G --time=0:30:00 \
	--wrap "source pytorch.venvsource/bin/activate && python -u tools/build_graphs.py $D --benchmarks $BENCH/benchmarks --jobs 4")

runs=()
for kind in transformer tokens; do
	train="python -u models/train_gnn.py train $D --config-index $BEST --set kind=$kind --out $R/gnn_$kind --folds 5 --save-networks"
	# one fold at a time per model (two GPUs in all); round 5's sage folds took 1.3-2.5 h, attention costs more
	folds=$(sbatch --parsable -J round10_$kind --dependency=afterok:$GRAPHS --array=1-5%1 $(log %x_%a.out) --open-mode=append \
		-p gpu --gres=gpu:1 --cpus-per-task=2 --mem=16G --time=10:00:00 \
		--wrap "source pytorch.venvsource/bin/activate && $train --fold \$SLURM_ARRAY_TASK_ID")
	# selector time on every instance, five networks, as round 7's (12 at once, one thread each)
	latency=$(sbatch --parsable -J round10_${kind}_latency --dependency=afterok:$GRAPHS $(log %x_%j.out) \
		--cpus-per-task=12 --mem=48G --time=2:00:00 --wrap "source pytorch.venvsource/bin/activate && python -u tools/latency.py \
		$D --kind $kind --edges paths --networks 5 --benchmarks $BENCH/benchmarks --out $R/latency/$kind.json")
	[ -f $D/gnn-$kind/config.json ] || python tools/derive_dataset.py $D --name ${D#datasets/}/gnn-$kind
	select=$(sbatch --parsable -J round10_${kind}_select --dependency=afterok:$folds:$latency $(log %x_%j.out) \
		--cpus-per-task=2 --mem=16G --time=1:00:00 --wrap "source pytorch.venvsource/bin/activate && \
		$train --rescore --latency $R/latency/$kind.json && python models/train_gnn.py select $R/gnn_$kind --dataset-out $D/gnn-$kind")
	runs+=($select)
	PLOTS+=" --run MAPFAST_GNN_$kind $D/gnn-$kind $R/gnn_$kind/${BEST/sage/$kind}/results.json"
	echo "$kind: folds $folds, latency $latency, selection $select"
done

G=experiments/round_7/inference/optimized/$BEST
PLOT=$(sbatch --parsable -J round10_comparison --dependency=afterok:$(IFS=:; echo "${runs[*]}") $(log %x_%j.out) \
	--time=0:15:00 --mem=4G --mail-type=END,FAIL --mail-user=milan_capoor@brown.edu \
	--wrap "source pytorch.venvsource/bin/activate && python -u tools/plots.py --run MAPFAST_GNN $D/gnn-optimized $G/results.json \
	$PLOTS -o $R/comparison")
echo "graphs: $GRAPHS, comparison: $PLOT ($R/comparison)"

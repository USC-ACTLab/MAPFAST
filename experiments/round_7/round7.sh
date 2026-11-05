#!/bin/bash
#SBATCH -J round7_setup
#SBATCH -t 0:30:00
#SBATCH --mem=8G
#SBATCH -o /oscar/home/mcapoor/MAPFASTv2/experiments/round_7/logs/%x_%j.out
#SBATCH --mail-type=ALL
#SBATCH --mail-user=milan_capoor@brown.edu
# Round 7 (see experiments/EXPERIMENTS.md). One-off: delete after the round. From MAPFAST on the cluster:
#   mkdir -p experiments/round_7/logs && sbatch experiments/round_7/round7.sh
# Rebuilds ten-solvers' graphs (breadth-first shortest paths), sweeps MAPFAST-GNN's four losses x two edge sets with
# 5-fold cross-validation, trains the paths/runtime configuration again with folds grouped by scenario file, by map,
# and as a smaller network (width 64, depth 3), and times every selector on every instance ("latency": round 5's
# pipeline, the new one for each network, the CNN). A last run ("select") counts each selector's time in its runtime,
# rescoring the trained folds, and plots the losses and the selectors' speed (unoptimized against optimized).

set -eo pipefail
cd ~/MAPFASTv2
D=datasets/movingai_10-500-agents_300s/ten-solvers
R=experiments/round_7
L=$R/latency
BENCH=~/MAPF-Benchmarking
export LOGS=$R/logs
mkdir -p $LOGS $L
source pytorch.venvsource/bin/activate

# the last commit with round 5's selector (A* paths, a dense buffer per relation, every cell)
UNOPTIMIZED=1c0f1b91f
# timed like the solver benchmark: 12 instances at once on 12 cores, one thread each
LATENCY=(
	"$R/unoptimized_code/tools/latency.py $D --edges paths --out $L/unoptimized_paths.json"
	"tools/latency.py $D --edges paths --out $L/paths.json"
	"tools/latency.py $D --edges ends --out $L/ends.json"
	"tools/latency.py $D --edges paths --hidden 64 --layers 3 --out $L/small.json"
	"tools/latency.py $D --model cnn --networks 1 --out $L/cnn.json"
)

# rescore DIR LATENCY [train_gnn.py options]: DIR's trained folds of paths/runtime (or as set), with LATENCY's seconds
rescore() {
	python -u models/train_gnn.py train $D --config-index sage_h128_l4_lr0.001_paths_runtime --out $1 --folds 5 --rescore \
		--latency $L/$2.json "${@:3}"
}

case "$1" in
"")
	python -c "import scipy" 2>/dev/null || pip install --no-cache-dir scipy
	# breadth-first search breaks ties between shortest paths differently from A*, so the graphs are rebuilt
	[ -f $D/graphs.pkl ] && [ ! -f $D/graphs-astar.pkl ] && mv $D/graphs.pkl $D/graphs-astar.pkl
	OUT=$R/gnn_sweep VARIANT=gnn-round7 FOLDS=5 TRAIN_TIME=24:00:00 ./scripts/sweep_gnn.sh $D 2>&1 | tee $LOGS/gnn_jobs.txt
	GRAPHS=$(sed -n 's/^graphs: job \([0-9]*\).*/\1/p' $LOGS/gnn_jobs.txt)
	SELECT=$(sed -n 's/^select: job \([0-9]*\).*/\1/p' $LOGS/gnn_jobs.txt)

	EXTRA=""
	for run in "group_scenario --group scenario" "group_map --group map" "small --set hidden=64 --set layers=3"; do
		EXTRA+=:$(sbatch --parsable -J gnn_${run%% *} ${GRAPHS:+--dependency=afterok:$GRAPHS} -o "$LOGS/%x_%j.out" -e "$LOGS/%x_%j.err" \
			-p gpu --gres=gpu:1 --cpus-per-task=4 --time=24:00:00 --mem=48G \
			--wrap "source pytorch.venvsource/bin/activate && python -u models/train_gnn.py train $D --config-index sage_h128_l4_lr0.001_paths_runtime --out $R/gnn_${run%% *} --folds 5 ${run#* }")
	done
	rm -rf $R/unoptimized_code && mkdir -p $R/unoptimized_code
	git archive $UNOPTIMIZED models tools | tar -x -C $R/unoptimized_code
	cp tools/latency.py $R/unoptimized_code/tools/
	EXTRA+=:$(sbatch --parsable -J latency --array=0-$((${#LATENCY[@]} - 1)) -o "$LOGS/%x_%A_%a.out" -e "$LOGS/%x_%A_%a.err" \
		--nodes=1 --cpus-per-task=12 --mem=48G --time=24:00:00 experiments/round_7/round7.sh latency)
	sbatch -J round7_select --dependency=afterany:$SELECT$EXTRA experiments/round_7/round7.sh select
	;;
latency)
	python -u ${LATENCY[$SLURM_ARRAY_TASK_ID]} --benchmarks $BENCH/benchmarks --jobs 12
	;;
select)
	for config in $R/gnn_sweep/*/; do
		name=$(basename $config)
		[[ $name == *_paths_* ]] && edges=paths || edges=ends
		python -u models/train_gnn.py train $D --config-index $name --out $R/gnn_sweep --folds 5 --rescore --latency $L/$edges.json
	done
	for group in scenario map; do
		rescore $R/gnn_group_$group paths --group $group || echo "no grouped ($group) folds"
	done

	# selector speed: round 5's model as it ran, its configuration retrained with the fast pipeline, the small network;
	# the test picks of five fold networks or of the first only
	runs=()
	for spec in "unoptimized experiments/round_5/gnn_sweep/sage_h128_l4_lr0.001_paths_runtime unoptimized_paths 5" \
		"optimized $R/gnn_sweep/sage_h128_l4_lr0.001_paths_runtime paths 5" \
		"optimized_single $R/gnn_sweep/sage_h128_l4_lr0.001_paths_runtime paths 1" \
		"small $R/gnn_small/sage_h64_l3_lr0.001_paths_runtime small 5 --set hidden=64 --set layers=3" \
		"small_single $R/gnn_small/sage_h64_l3_lr0.001_paths_runtime small 1 --set hidden=64 --set layers=3"; do
		read variant source latency networks options <<< "$spec"
		mkdir -p $R/inference/$variant/$(basename $source)
		cp $source/fold*of5.npz $R/inference/$variant/$(basename $source)/
		rescore $R/inference/$variant $latency --networks $networks $options
		[ -f $D/gnn-$variant/config.json ] || python tools/derive_dataset.py $D --name ${D#datasets/}/gnn-$variant
		python models/train_gnn.py select $R/inference/$variant --dataset-out $D/gnn-$variant
		runs+=(--run MAPFAST_GNN_$variant $D/gnn-$variant $R/inference/$variant/$(basename $source)/results.json)
	done
	python tools/plots.py "${runs[@]}" --run MAPFASTv2 $D experiments/round_5/logs/MAPFASTv2_7883079.out $L/cnn.json \
		-o $R/inference_comparison

	runs=()
	for loss in ce runtime censored soft; do
		[ -f $D/gnn-$loss/config.json ] || python tools/derive_dataset.py $D --name ${D#datasets/}/gnn-$loss
		best=$(python models/train_gnn.py select $R/gnn_sweep --where loss=$loss --dataset-out $D/gnn-$loss |
			tee -a /dev/stderr | sed -n 's/^Best: \([^ ]*\).*/\1/p')
		runs+=(--run MAPFAST_GNN_$loss $D/gnn-$loss $R/gnn_sweep/$best/results.json)
	done
	python tools/plots.py "${runs[@]}" \
		--run MAPFAST_GNN_round5 $D/gnn-unoptimized $R/inference/unoptimized/sage_h128_l4_lr0.001_paths_runtime/results.json \
		--run MAPFASTv2 $D experiments/round_5/logs/MAPFASTv2_7883079.out $L/cnn.json \
		-o $R/comparison
	[ -f $D/gnn-round7/config.json ] || python tools/derive_dataset.py $D --name ${D#datasets/}/gnn-round7
	python models/train_gnn.py select $R/gnn_sweep --dataset-out $D/gnn-round7
	# out-of-fold speedups with grouped folds: how much of the gain carries over to unseen scenario files or maps
	for group in scenario map; do
		python models/train_gnn.py select $R/gnn_group_$group || echo "no grouped ($group) results"
	done
	;;
esac

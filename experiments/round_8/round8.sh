#!/bin/bash
# Round 8 (see experiments/EXPERIMENTS.md): independence detection on top of the selector. From MAPFAST on the cluster:
#   mkdir -p experiments/round_8/logs && bash experiments/round_8/round8.sh selector    # GPU, ~2 h: the selector's weights
#   SELECTOR_JOB=<its job id> bash experiments/round_8/round8.sh                        # everything else
#   bash experiments/round_8/round8.sh ecbs                                             # every method with ECBS (w = 1.5)
#   bash experiments/round_8/round8.sh mddsat     # ID, LayeredMAPF, PID(+) with MDD-SAT on every group (ablation instances)
#   CALIBRATION_JOB=<id> SELECTOR_JOB=<id> bash experiments/round_8/round8.sh improve    # PID+, its ablations, full ID,
#       dynamic LayeredMAPF, calibrated probabilities, the selector on sub-instances; then merges and reports again
#   SELECTOR_JOB=<id> AFTER=<ids> bash experiments/round_8/round8.sh calibration    # resume calibration, fit again
#   SELECTOR_JOB=<id> TASKS=0-9 bash experiments/round_8/round8.sh improved           # some improvement tasks again
#   bash experiments/round_8/round8.sh finish    # killed runs again, calibrated PID, no-decomposition baseline, report
#   bash experiments/round_8/round8.sh full      # GPU, ~2 x 3 h: the full 5-network selector, its picks of the groups
#   bash experiments/round_8/round8.sh bcp2id    # ID with bcp2 on every group (Best single solver + ID)
# Instances: the test split plus 200 unsolved instances of 250-500 agents. Calibration starts at once; the methods
# (tools/decompose.py, run by tools/decomposition_experiment.py) wait for the selector; a last job merges and reports.
set -eo pipefail
cd ~/MAPFASTv2
D=datasets/movingai_10-500-agents_300s/ten-solvers
R=experiments/round_8
OUT=$R/decomposition
LOGS=$R/logs
BENCH=~/MAPF-Benchmarking
RESULTS=$BENCH/experiments/movingai_10-500-agents_300s_bcp1-lazycbs/results.csv
SELECTOR=$R/selector/sage_h64_l3_lr0.001_paths_runtime/fold1of5.pt
# round 7's full selector (its validation choice: width 128, depth 4, ends, runtime loss, five fold networks),
# retrained to keep every fold's weights
FULL=$R/selector_full/sage_h128_l4_lr0.001_ends_runtime
TRAIN_FULL="python -u models/train_gnn.py train $D --config-index sage_h128_l4_lr0.001_ends_runtime --out $R/selector_full --folds 5 --save-networks"
# round 7's choice for this network (small, paths/runtime, first fold network only)
EPOCH=$(python3 -c "import json; print(json.load(open('experiments/round_7/inference/small_single/sage_h64_l3_lr0.001_paths_runtime/results.json'))['epoch'])")
SHARDS=${SHARDS:-40}
CALIBRATION_SHARDS=${CALIBRATION_SHARDS:-16}
setup="module load boost yaml-cpp gurobi && source pytorch.venvsource/bin/activate && export MPLBACKEND=Agg"
EXPERIMENT="python -u tools/decomposition_experiment.py"
COMMON="--benchmarks $BENCH/benchmarks --benchmarking $BENCH --results $RESULTS --timeout 300"
mkdir -p $LOGS $OUT

# calibration array (no selector; cbsh2_rtc_chbp samples groups whose uniform solutions are too rare); prints its id
submit_calibration() {
	sbatch --parsable -J round8_calibration --array=0-$((CALIBRATION_SHARDS - 1)) -o "$LOGS/%x_%a.out" \
		-e "$LOGS/%x_%a.err" --open-mode=append --cpus-per-task=1 --mem=8G --time=6:00:00 \
		--wrap "$setup && $EXPERIMENT calibrate $OUT $COMMON --policy cbsh2_rtc_chbp --shard \$SLURM_ARRAY_TASK_ID --shards $CALIBRATION_SHARDS"
}
# after CALIBRATION (if given): fit the calibrated probabilities, then PID with them on the ablation instances; prints its id
submit_corrected() {
	local fitted=$(sbatch --parsable -J round8_fit ${1:+--dependency=afterok:$1} -o "$LOGS/%x_%j.out" -e "$LOGS/%x_%j.err" \
		--cpus-per-task=1 --mem=8G --time=0:30:00 \
		--wrap "source pytorch.venvsource/bin/activate && $EXPERIMENT merge $OUT && $EXPERIMENT fit $OUT")
	sbatch --parsable -J round8_corrected --dependency=afterok:$fitted${SELECTOR_JOB:+:$SELECTOR_JOB} --array=0-9 \
		-o "$LOGS/%x_%a.out" -e "$LOGS/%x_%a.err" --open-mode=append --nodes=1 --cpus-per-task=12 --mem=96G --time=4:00:00 \
		--wrap "$setup && $EXPERIMENT run $OUT $COMMON --selector $SELECTOR --epoch $EPOCH --workers 12 --tag _corrected \
		--methods pid_corrected --main none --option correction $OUT/npc_correction.json --shard \$SLURM_ARRAY_TASK_ID --shards 10"
}

# one (instance, method) at a time with 12 solvers at once; the ablations only on the ablation instances; $1: the
# array's tasks (of SHARDS), $2: more run options; prints its id
submit_methods() {
	sbatch --parsable -J round8_methods ${SELECTOR_JOB:+--dependency=afterok:$SELECTOR_JOB} --array=$1 \
		-o "$LOGS/%x_%a.out" -e "$LOGS/%x_%a.err" --open-mode=append --nodes=1 --cpus-per-task=12 --mem=96G --time=8:00:00 \
		--wrap "$setup && $EXPERIMENT run $OUT $COMMON --selector $SELECTOR --epoch $EPOCH --workers 12 $2 \
		--methods whole standley layered routing pid pid_stoer_wagner pid_karger pid_components pid_restart naive_space naive_time layered_parallel \
		--shard \$SLURM_ARRAY_TASK_ID --shards $SHARDS"
}

# PID+, Standley's full ID and dynamic LayeredMAPF everywhere; PID+'s components on the ablation instances; $1: the
# array's tasks (of SHARDS), $2: more run options; prints its id
submit_improved() {
	sbatch --parsable -J round8_improved ${SELECTOR_JOB:+--dependency=afterok:$SELECTOR_JOB} --array=$1 -o "$LOGS/%x_%a.out" \
		-e "$LOGS/%x_%a.err" --open-mode=append --nodes=1 --cpus-per-task=12 --mem=96G --time=8:00:00 \
		--wrap "$setup && $EXPERIMENT run $OUT $COMMON --selector $SELECTOR --epoch $EPOCH --workers 12 --tag _improved $2 \
		--methods standley_avoid layered_dynamic pid_plus pid_avoid pid_paths pid_runtime pid_race \
		--main standley_avoid layered_dynamic pid_plus --shard \$SLURM_ARRAY_TASK_ID --shards $SHARDS"
}

case "$1" in
selector)
	# round 7's best selector (small paths/runtime network, first fold only), retrained to keep its weights
	sbatch -J round8_selector -o "$LOGS/%x_%j.out" -e "$LOGS/%x_%j.err" -p gpu --gres=gpu:1 --cpus-per-task=2 \
		--mem=16G --time=3:00:00 --wrap "source pytorch.venvsource/bin/activate && python -u models/train_gnn.py train $D \
		--config-index sage_h128_l4_lr0.001_paths_runtime --set hidden=64 --set layers=3 --out $R/selector --folds 5 \
		--fold 1 --save-networks"
	;;
"")
	source pytorch.venvsource/bin/activate
	# networkx: the partitions; pyyaml: MAPF Benchmarking's solver wrappers
	python -c "import networkx, yaml" 2>/dev/null || pip install --no-cache-dir networkx pyyaml
	[ -f $OUT/instances.csv ] || $EXPERIMENT instances $OUT --dataset $D --results $RESULTS
	calibration=$(submit_calibration)
	methods=$(submit_methods 0-$((SHARDS - 1)))
	sbatch -J round8_report --dependency=afterany:$calibration:$methods -o "$LOGS/%x_%j.out" -e "$LOGS/%x_%j.err" \
		--cpus-per-task=1 --mem=8G --time=1:00:00 $R/round8.sh report
	echo "calibration: array $calibration, methods: array $methods (resubmit either with the same command to resume)"
	;;
ecbs)
	# every method with ECBS (w = 1.5) on every group: decomposition against a fast bounded-suboptimal solver
	# (PID+'s avoiding paths need the improvement arrays' memory)
	E=$R/decomposition_ecbs
	mkdir -p $E && cp $OUT/instances.csv $E/
	methods="single standley standley_avoid layered layered_dynamic routing pid pid_plus"
	array=$(sbatch --parsable -J round8_ecbs --array=0-19 -o "$LOGS/%x_%a.out" -e "$LOGS/%x_%a.err" --open-mode=append \
		--nodes=1 --cpus-per-task=12 --mem=96G --time=8:00:00 \
		--wrap "$setup && $EXPERIMENT run $E $COMMON --policy ecbs:1.5 --workers 12 --methods $methods \
		--main $methods --shard \$SLURM_ARRAY_TASK_ID --shards 20")
	sbatch -J round8_ecbs_report --dependency=afterany:$array -o "$LOGS/%x_%j.out" -e "$LOGS/%x_%j.err" --cpus-per-task=1 \
		--mem=8G --time=1:00:00 --wrap "source pytorch.venvsource/bin/activate && $EXPERIMENT merge $E && \
		python tools/decomposition_report.py $E --benchmark $RESULTS --policy ecbs:1.5"
	;;
mddsat)
	# MDD-SAT (reLOC's mdd encoding, Surynek et al. 2016) on every group, as in Surynek et al. 2017's ID + MDD-SAT;
	# on the ablation instances only (MDD-SAT times out often); best single solver and portfolio: benchmarked seconds
	M=$R/decomposition_mddsat
	mkdir -p $M && cp $OUT/instances.csv $M/
	methods="single standley standley_avoid layered_dynamic pid pid_plus"
	array=$(sbatch --parsable -J round8_mddsat --array=0-19 -o "$LOGS/%x_%a.out" -e "$LOGS/%x_%a.err" --open-mode=append \
		--nodes=1 --cpus-per-task=12 --mem=96G --time=8:00:00 \
		--wrap "$setup && $EXPERIMENT run $M $COMMON --policy reloc --workers 12 --methods $methods \
		--main none --shard \$SLURM_ARRAY_TASK_ID --shards 20")
	sbatch -J round8_mddsat_report --dependency=afterany:$array -o "$LOGS/%x_%j.out" -e "$LOGS/%x_%j.err" --cpus-per-task=1 \
		--mem=8G --time=1:00:00 --wrap "source pytorch.venvsource/bin/activate && \
		$EXPERIMENT run $M $COMMON --policy bcp2 --methods whole --main none && \
		$EXPERIMENT run $M $COMMON --policy portfolio --methods whole --main none && \
		$EXPERIMENT merge $M && python tools/decomposition_report.py $M --benchmark $RESULTS --policy reloc"
	echo "mddsat: array $array (resubmit to resume)"
	;;
bcp2id)
	# ID with bcp2 on every group (no selector): Selector + ID's 1,847 runs averaged 86 s, so ~2.2 h a shard; then the report
	array=$(sbatch --parsable -J round8_bcp2id --array=0-19 -o "$LOGS/%x_%a.out" -e "$LOGS/%x_%a.err" --open-mode=append \
		--nodes=1 --cpus-per-task=12 --mem=48G --time=6:00:00 \
		--wrap "$setup && $EXPERIMENT run $OUT $COMMON --policy bcp2 --workers 12 --tag _bcp2id --methods standley \
		--main standley --shard \$SLURM_ARRAY_TASK_ID --shards 20")
	sbatch -J round8_report --dependency=afterany:$array -o "$LOGS/%x_%j.out" -e "$LOGS/%x_%j.err" --cpus-per-task=1 \
		--mem=8G --time=1:00:00 $R/round8.sh report
	echo "bcp2id: array $array (resubmit to resume)"
	;;
improve)
	source pytorch.venvsource/bin/activate
	SELECTED="--selector $SELECTOR --epoch $EPOCH --workers 12"
	improved=$(submit_improved 0-$((SHARDS - 1)))
	corrected=$(submit_corrected ${CALIBRATION_JOB:?set CALIBRATION_JOB})
	# every solver (60 s) on three of PID's groups per ablation instance, against the selector's picks
	groups=$(sbatch --parsable -J round8_groups ${SELECTOR_JOB:+--dependency=afterok:$SELECTOR_JOB} --array=0-19 -o "$LOGS/%x_%a.out" -e "$LOGS/%x_%a.err" --open-mode=append \
		--nodes=1 --cpus-per-task=12 --mem=32G --time=3:00:00 \
		--wrap "$setup && $EXPERIMENT groups $OUT $COMMON $SELECTED --timeout 60 --pairs 3 --shard \$SLURM_ARRAY_TASK_ID --shards 20")
	sbatch -J round8_report --dependency=afterany:$improved:$corrected:$groups \
		-o "$LOGS/%x_%j.out" -e "$LOGS/%x_%j.err" --cpus-per-task=1 --mem=8G --time=1:00:00 $R/round8.sh report
	echo "improved: array $improved, corrected: array $corrected, groups: array $groups"
	;;
improved)
	# some of the improvements' tasks again (resumable), e.g. TASKS=0-9
	echo "improved: array $(submit_improved ${TASKS:?set TASKS, e.g. 0-9})"
	;;
finish)
	# the runs whose solvers died from a signal (Dec 1, 07:00-11:30, any node) and the two shards orz900d's path-count
	# overflow stopped, again; PID with calibrated probabilities; every instance solved whole by the selector's pick,
	# timed live like the methods (the whole-instance rows use benchmarked seconds); then the report
	methods=$(submit_methods 3,5,16,18,20,23-32,37,38 --retry)
	improved=$(submit_improved 13,19,27,29,30,35 --retry)
	corrected=$(submit_corrected)
	single=$(sbatch --parsable -J round8_single --array=0-$((SHARDS - 1)) -o "$LOGS/%x_%a.out" -e "$LOGS/%x_%a.err" \
		--open-mode=append --cpus-per-task=1 --mem=8G --time=2:00:00 \
		--wrap "$setup && $EXPERIMENT run $OUT $COMMON --selector $SELECTOR --epoch $EPOCH --workers 1 --tag _single \
		--methods single --main single --shard \$SLURM_ARRAY_TASK_ID --shards $SHARDS")
	sbatch -J round8_report --dependency=afterany:$methods:$improved:$corrected:$single -o "$LOGS/%x_%j.out" \
		-e "$LOGS/%x_%j.err" --cpus-per-task=1 --mem=8G --time=1:00:00 $R/round8.sh report
	echo "methods: array $methods, improved: array $improved, corrected: array $corrected, single: array $single"
	;;
full)
	# the folds (two GPUs at once), then the epoch on their pooled out-of-fold outputs, then its picks of the groups
	folds=$(sbatch --parsable -J round8_full --array=1-5%2 -o "$LOGS/%x_%a.out" -e "$LOGS/%x_%a.err" --open-mode=append \
		-p gpu --gres=gpu:1 --cpus-per-task=2 --mem=16G --time=4:00:00 \
		--wrap "source pytorch.venvsource/bin/activate && $TRAIN_FULL --fold \$SLURM_ARRAY_TASK_ID")
	selected=$(sbatch --parsable -J round8_full_select --dependency=afterok:$folds -o "$LOGS/%x_%j.out" -e "$LOGS/%x_%j.err" \
		--cpus-per-task=2 --mem=16G --time=1:00:00 --wrap "source pytorch.venvsource/bin/activate && $TRAIN_FULL")
	sbatch -J round8_repick --dependency=afterok:$selected -o "$LOGS/%x_%j.out" -e "$LOGS/%x_%j.err" \
		--cpus-per-task=1 --mem=16G --time=2:00:00 $R/round8.sh repick
	echo "folds: array $folds, selection: $selected"
	;;
repick)
	# the full selector's picks of the groups check's sub-instances (same groups: --pairs 3), then the report
	source pytorch.venvsource/bin/activate
	module load boost yaml-cpp gurobi
	epoch=$(python3 -c "import json; print(json.load(open('$FULL/results.json'))['epoch'])")
	$EXPERIMENT groups $OUT $COMMON --selector $FULL/fold{1..5}of5.pt --epoch $epoch --repick full --pairs 3
	$R/round8.sh report
	;;
calibration)
	# calibration (resumed), then the fit and the corrected runs; AFTER=<ids> delays the final report for other jobs too
	rm -f $OUT/npc_correction.json
	calibration=$(submit_calibration)
	corrected=$(submit_corrected $calibration)
	sbatch -J round8_report --dependency=afterany:$corrected${AFTER:+:$AFTER} -o "$LOGS/%x_%j.out" -e "$LOGS/%x_%j.err" \
		--cpus-per-task=1 --mem=8G --time=1:00:00 $R/round8.sh report
	echo "calibration: array $calibration, corrected: array $corrected"
	;;
report)
	source pytorch.venvsource/bin/activate
	# best single solver (always bcp2) and every solver at once (the first to finish): benchmarked seconds
	$EXPERIMENT run $OUT $COMMON --policy bcp2 --methods whole
	$EXPERIMENT run $OUT $COMMON --policy portfolio --methods whole
	$EXPERIMENT merge $OUT
	python tools/decomposition_report.py $OUT --benchmark $RESULTS
	;;
esac

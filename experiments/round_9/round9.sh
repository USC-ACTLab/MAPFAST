#!/bin/bash
# Round 9 (see experiments/EXPERIMENTS.md): MAPFAST and MAPFASTER baselines as their released code trains them, each on
# its original portfolio (bcp2, cbs, cbsh2_rtc, reloc: both papers' BCP, CBS, CBSH, SAT) and on our ten solvers, timed like
# every selector and compared with round 7's MAPFAST-GNN. From MAPFAST on the cluster:
#   mkdir -p experiments/round_9/logs && bash experiments/round_9/round9.sh
# MAPFAST (USC-ACTLab/MAPFAST, json_files/config.json): stretched 320 x 320 images, all three heads, batch 16, 10 epochs,
# Adam (lr 0.001), no augmentation, last epoch. MAPFASTER (its repository): longest side to 320 and padded, ImageNet
# normalization, cross-entropy, batch 64, fit_one_cycle(9, lr_max 0.001), early stopping on validation loss, last epoch.
set -eo pipefail
cd ~/MAPFASTv2
B=datasets/movingai_10-500-agents_300s
D=$B/ten-solvers
R=experiments/round_9
LOGS=$R/logs
mkdir -p $LOGS $R/latency
source pytorch.venvsource/bin/activate

# round 5's MAPFASTv2_aux (15 epochs, 6 augmented copies) took 2.3 h; these see 1/9 as many images
JOBS= RUNS=
for portfolio in four ten; do
	P=$B/$portfolio-solvers
	python tools/derive_dataset.py $P --name ${P#datasets/}/mapfast --aux --epochs 10 \
		--set augmentation=1 batch_size=16 'select="last"'
	python tools/derive_dataset.py $P --name ${P#datasets/}/mapfaster --epochs 9 \
		--set augmentation=1 batch_size=64 'model="mapfaster"' 'encoding="mapfaster"' 'schedule="mapfaster"' 'select="last"'
	for model in mapfast mapfaster; do
		name=${model^^}_$portfolio
		id=$(sbatch --parsable -J $name -o "$LOGS/%x_%j.out" -e "$LOGS/%x_%j.err" --time=1:30:00 \
			--export=ALL,LOG_DIR=$LOGS scripts/train.sh $P/$model)
		# selector time on the test instances, as round 7's (12 at once, one thread each; its CNN took 11 min on all)
		latency=$(sbatch --parsable -J ${name}_latency -o "$LOGS/%x_%j.out" -e "$LOGS/%x_%j.err" \
			--cpus-per-task=12 --mem=24G --time=1:00:00 --wrap "source pytorch.venvsource/bin/activate
python -u tools/latency.py $P --model $model --networks 1 --split test --benchmarks ~/MAPF-Benchmarking/benchmarks --out $R/latency/$name.json")
		JOBS+=:$id:$latency
		RUNS+=" --run $name $P/$model $LOGS/${name}_$id.out $R/latency/$name.json"
		echo "$name: training job $id, latency job $latency"
	done
done

G=experiments/round_7/inference
PLOT=$(sbatch --parsable -J round9_comparison --dependency=afterok$JOBS -o "$LOGS/%x_%j.out" \
	-e "$LOGS/%x_%j.err" --time=0:15:00 --mem=4G --mail-type=END,FAIL --mail-user=milan_capoor@brown.edu \
	--wrap "source pytorch.venvsource/bin/activate && python -u tools/plots.py $RUNS \
	--run MAPFASTv2 $D experiments/round_5/logs/MAPFASTv2_7883079.out experiments/round_7/latency/cnn.json \
	--run MAPFAST_GNN $D/gnn-round7 experiments/round_7/gnn_sweep/sage_h128_l4_lr0.001_ends_runtime/results.json \
	--run MAPFAST_GNN_small $D/gnn-small_single $G/small_single/sage_h64_l3_lr0.001_paths_runtime/results.json \
	-o $R/comparison")
echo "Comparison: job $PLOT ($R/comparison)"

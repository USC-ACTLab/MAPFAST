#!/bin/bash
# Round 11 (see experiments/EXPERIMENTS.md): round 7's selectors and the CNN timed again with their networks on a GPU,
# batching the instances whose encodings are ready (tools/latency.py --device cuda), then rescored with that time.
# Picks are unchanged; only the selection time differs. From MAPFAST on the cluster:
#   mkdir -p experiments/round_11/logs && bash experiments/round_11/round11.sh
set -eo pipefail
cd ~/MAPFASTv2
D=datasets/movingai_10-500-agents_300s/ten-solvers
R=experiments/round_11
L=$R/latency
LOGS=$R/logs
BENCH=~/MAPF-Benchmarking
mkdir -p $LOGS $L
log() { echo -o "$LOGS/$1" -e "$LOGS/${1%.out}.err"; }

# name, latency.py options; 12 encoding workers plus the GPU process (round 7's CPU timing took 11-25 min per selector)
jobs=
for spec in "full --edges ends" "small --edges paths --hidden 64 --layers 3" "cnn --model cnn --networks 1"; do
	read name options <<< "$spec"
	jobs+=:$(sbatch --parsable -J round11_latency_$name $(log %x_%j.out) -p gpu --gres=gpu:1 --cpus-per-task=13 --mem=48G \
		--time=1:00:00 --wrap "source pytorch.venvsource/bin/activate && python -u tools/latency.py $D $options --device cuda \
		--benchmarks $BENCH/benchmarks --out $L/$name.json")
done

# round 7's trained folds rescored with the GPU times (no training), then the comparison
# rescore OUT NAME SOURCE LATENCY [train_gnn.py options]: round_7/SOURCE/NAME's folds (NAME after the options' overrides)
rescore='rescore() { mkdir -p '$R'/$1/$2 && cp experiments/round_7/$3/$2/fold*of5.npz '$R'/$1/$2/ &&
	python -u models/train_gnn.py train '$D' --config-index sage_h128_l4_lr0.001_${2##*0.001_} --out '$R'/$1 --folds 5 --rescore \
	--latency '$L'/$4.json "${@:5}"; }'
sbatch -J round11_select --dependency=afterok$jobs $(log %x_%j.out) --cpus-per-task=2 --mem=16G --time=1:00:00 \
	--mail-type=END,FAIL --mail-user=milan_capoor@brown.edu --wrap "source pytorch.venvsource/bin/activate && $rescore
rescore full sage_h128_l4_lr0.001_ends_runtime gnn_sweep full
rescore small sage_h64_l3_lr0.001_paths_runtime gnn_small small --set hidden=64 --set layers=3
rescore small_single sage_h64_l3_lr0.001_paths_runtime gnn_small small --set hidden=64 --set layers=3 --networks 1
python -u tools/plots.py --run MAPFAST_GNN $D/gnn-round7 $R/full/sage_h128_l4_lr0.001_ends_runtime/results.json \
	--run MAPFAST_GNN_small $D/gnn-small_single $R/small_single/sage_h64_l3_lr0.001_paths_runtime/results.json \
	--run MAPFASTv2 $D experiments/round_5/logs/MAPFASTv2_7883079.out $L/cnn.json -o $R/comparison
grep -h test_runtime $R/*/*/results.json"

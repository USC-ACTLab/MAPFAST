'''
Selection overhead per instance, timed like the solver benchmark (wall clock, one thread per instance, --jobs at once):
reading the map and scenario, shortest paths, features (or the CNN's image) and each network's forward pass; start-up
(imports, loading the networks) is spread over the instances. Untrained networks: weights do not change the time.
Writes {'startup': seconds, 'instances': {instance: [encoding, network 1, ..., network K]}}.

	python tools/latency.py DATASET --benchmarks ~/MAPF-Benchmarking/benchmarks --edges paths --networks 5 --out FILE.json
'''
import time
START = time.perf_counter()
import argparse
import io
import json
import multiprocessing
import os
import sys

import numpy as np
import torch

from build_graphs import GLOBAL_FEATURES, NODE_FEATURES, build_scenario
from movingai import load_map, map_name, scen_name

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models'))
from gnn import KINDS, inputs, network
from train_gnn import split

# the CNN selectors and their encodings (utils.prepare)
CNNS = {'cnn': 'resize', 'mapfast': 'resize', 'mapfaster': 'mapfaster'}

def gnn_config(args):
	return {'kind': args.kind, 'hidden': args.hidden, 'layers': args.layers, 'edges': args.edges}

def networks(args, solvers):
	'''args.networks networks, saved and loaded as a selector would.'''
	if args.model in CNNS:
		from utils import MAPFASTER, InceptionClassificationNet
		heads = (1, 1, 1) if args.model == 'mapfast' else (1, 0, 0)
		nets = [MAPFASTER(solvers) if args.model == 'mapfaster' else InceptionClassificationNet(*heads, solvers=solvers)
				for _ in range(args.networks)]
	else:
		nets = [network(gnn_config(args), len(NODE_FEATURES), len(GLOBAL_FEATURES), solvers) for _ in range(args.networks)]
	saved = io.BytesIO()
	torch.save([net.state_dict() for net in nets], saved)
	saved.seek(0)
	for net, state in zip(nets, torch.load(saved)):
		net.load_state_dict(state)
	return [net.eval() for net in nets]

def start_worker(args, solvers):
	global ARGS, NETS
	torch.set_num_threads(1)
	ARGS, NETS = args, networks(args, solvers)

def encode(name):
	'''The networks' input for one instance, from the MovingAI files.'''
	m, scen = map_name(name), scen_name(name)
	files = os.path.join(ARGS.benchmarks, m, m + '.map'), os.path.join(ARGS.benchmarks, m, scen + '.scen')
	graph, scenario, instances = build_scenario(files + ([name],))
	if ARGS.model in CNNS:
		from benchmark_dataset import render
		from utils import prepare
		obstacles = load_map(files[0])
		cells = np.argwhere(~obstacles)
		paths = np.split(cells[scenario['paths']], scenario['offsets'][1:-1])
		image = render(obstacles, cells[scenario['start']], cells[scenario['goal']], paths)
		return (prepare(torch.from_numpy(image).permute(2, 0, 1), CNNS[ARGS.model]).unsqueeze(0),)
	return inputs([name], {'maps': {m: graph}, 'scenarios': {scen: scenario}, 'instances': instances}, 'cpu', None,
				  gnn_config(ARGS)) + (1,)

def measure(name):
	load_map.cache_clear()
	start = time.perf_counter()
	inputs = encode(name)
	seconds = [time.perf_counter() - start]
	with torch.inference_mode():
		for net in NETS:
			start = time.perf_counter()
			net(*inputs)
			seconds.append(time.perf_counter() - start)
	return name, seconds

if __name__ == '__main__':
	parser = argparse.ArgumentParser(description='Time MAPFAST-GNN (or the CNN) as a selector, one thread per instance')
	parser.add_argument('dataset', help='Dataset folder, e.g. datasets/movingai_10-500-agents_300s/ten-solvers')
	parser.add_argument('--benchmarks', default=os.path.expanduser('~/MAPF-Benchmarking/benchmarks'), help='MAPF Benchmarking benchmarks/ directory')
	parser.add_argument('--out', required=True, help='Output .json file')
	parser.add_argument('--model', choices=['gnn'] + list(CNNS), default='gnn',
						help='cnn: MAPFASTv2; mapfast: with its auxiliary outputs; mapfaster')
	parser.add_argument('--kind', choices=list(KINDS) + ['tokens'], default='sage', help='gnn: train_gnn.py\'s kind')
	parser.add_argument('--edges', choices=['ends', 'paths'], default='paths')
	parser.add_argument('--hidden', type=int, default=128)
	parser.add_argument('--layers', type=int, default=4)
	parser.add_argument('--networks', type=int, default=5, help='Networks run per instance (an ensemble; default 5)')
	parser.add_argument('--split', choices=['all', 'test'], default='all', help='Instances to time (default all)')
	parser.add_argument('--jobs', type=int, default=12, help='Instances timed at once, one thread each (default 12, as the solver benchmark)')
	parser.add_argument('--limit', type=int, default=None, help='Only time the first n instances (a test)')
	args = parser.parse_args()
	args.benchmarks = os.path.expanduser(args.benchmarks)

	torch.set_num_threads(1)
	train, valid, test, config, _ = split(args.dataset)
	networks(args, len(config['mapping']))
	startup = time.perf_counter() - START
	names = (test if args.split == 'test' else sorted(train + valid + test))[:args.limit]
	with multiprocessing.get_context('spawn').Pool(args.jobs, start_worker, (args, len(config['mapping']))) as pool:
		instances = dict(pool.imap_unordered(measure, names, chunksize=4))
	parts = np.array([instances[n] for n in names])
	with open(args.out + '.tmp', 'w') as f:
		json.dump({'startup': startup, 'settings': vars(args), 'instances': instances}, f)
	os.replace(args.out + '.tmp', args.out)
	print('{}: {} instances, start-up {:.1f} s; per instance encoding {:.0f} ms, each network {:.0f} ms (mean); '
		  'all {} networks: {:.1f} min in total'.format(args.out, len(names), startup, 1000 * parts[:, 0].mean(),
		  1000 * parts[:, 1:].mean(), args.networks, parts.sum() / 60))

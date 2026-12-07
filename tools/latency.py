'''
Selection overhead per instance, timed like the solver benchmark (wall clock, one thread per instance, --jobs at once):
reading the map and scenario, shortest paths, features (or the CNN's image) and each network's forward pass; start-up
(imports, loading the networks) is spread over the instances. Untrained networks: weights do not change the time.
--device cuda: the --jobs workers only read and encode; one process runs the networks on the GPU, on whatever
instances are ready (up to --batch at once), and an instance's encoding column also holds its wait for the batch.
Writes {'startup': seconds, 'instances': {instance: [encoding, network 1, ..., network K]}}.

	python tools/latency.py DATASET --benchmarks ~/MAPF-Benchmarking/benchmarks --edges paths --networks 5 --out FILE.json
'''
import time
START = time.perf_counter()
import argparse
import io
import queue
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
	ARGS, NETS = args, networks(args, solvers) if args.device == 'cpu' else []

def load(name):
	'''One instance from the MovingAI files: the CNN's image, or the GNN's (graph, scenario, instances).'''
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
		return prepare(torch.from_numpy(image).permute(2, 0, 1), CNNS[ARGS.model]).unsqueeze(0)
	return graph, scenario, instances

def batch(names, loaded, device):
	'''The networks' input for loaded instances.'''
	if ARGS.model in CNNS:
		return (torch.cat(loaded).to(device),)
	graphs = {'maps': {}, 'scenarios': {}, 'instances': {}}
	# each instance loads its scenario only up to its own agent count, so a batch keys scenarios by instance
	for name, (graph, scenario, instances) in zip(names, loaded):
		graphs['maps'][map_name(name)], graphs['scenarios'][name] = graph, scenario
		graphs['instances'][name] = {**instances[name], 'scenario': name}
	return inputs(names, graphs, device, None, gnn_config(ARGS)) + (len(names),)

def measure(name):
	load_map.cache_clear()
	start = time.perf_counter()
	x = batch([name], [load(name)], 'cpu')
	seconds = [time.perf_counter() - start]
	with torch.inference_mode():
		for net in NETS:
			start = time.perf_counter()
			net(*x)
			seconds.append(time.perf_counter() - start)
	return name, seconds

def loaded(name):
	'''GPU mode's worker: (name, start, instance); perf_counter is one clock for every process (CLOCK_MONOTONIC).'''
	load_map.cache_clear()
	return name, time.perf_counter(), load(name)

def serve(names, nets, pool):
	'''Runs the networks on the GPU on the instances whose encoding is ready, up to ARGS.batch at once.'''
	ready, errors = queue.Queue(), []
	for name in names:
		pool.apply_async(loaded, (name,), callback=ready.put, error_callback=errors.append)
	instances = {}
	while len(instances) < len(names) and not errors:
		group = [ready.get()]
		while len(group) < ARGS.batch:
			try:
				group.append(ready.get_nowait())
			except queue.Empty:
				break
		batch_names = [g[0] for g in group]
		x = batch(batch_names, [g[2] for g in group], ARGS.device)
		torch.cuda.synchronize()
		start = time.perf_counter()
		seconds = []
		with torch.inference_mode():
			for net in nets:
				net(*x)
				torch.cuda.synchronize()
				seconds.append(time.perf_counter() - start - sum(seconds))
		for name, started, _ in group:
			instances[name] = [start - started] + seconds
	if errors:
		raise errors[0]
	return instances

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
	parser.add_argument('--device', default='cpu', help='cpu: each worker runs the networks; cuda: one GPU runs them in batches')
	parser.add_argument('--batch', type=int, default=12, help='cuda: most instances per forward pass (default 12, as --jobs)')
	args = parser.parse_args()
	args.benchmarks = os.path.expanduser(args.benchmarks)

	torch.set_num_threads(1)
	ARGS = args
	train, valid, test, config, _ = split(args.dataset)
	nets = [net.to(args.device) for net in networks(args, len(config['mapping']))]
	startup = time.perf_counter() - START
	names = (test if args.split == 'test' else sorted(train + valid + test))[:args.limit]
	with multiprocessing.get_context('spawn').Pool(args.jobs, start_worker, (args, len(config['mapping']))) as pool:
		instances = serve(names, nets, pool) if args.device != 'cpu' else dict(pool.imap_unordered(measure, names, chunksize=4))
	parts = np.array([instances[n] for n in names])
	with open(args.out + '.tmp', 'w') as f:
		json.dump({'startup': startup, 'settings': vars(args), 'instances': instances}, f)
	os.replace(args.out + '.tmp', args.out)
	print('{}: {} instances, start-up {:.1f} s; per instance encoding {:.0f} ms, each network {:.0f} ms (mean); '
		  'all {} networks: {:.1f} min in total'.format(args.out, len(names), startup, 1000 * parts[:, 0].mean(),
		  1000 * parts[:, 1:].mean(), args.networks, parts.sum() / 60))

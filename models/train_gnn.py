'''
Train (`train DATASET --config-index I --out DIR`) and select (`select DIR --dataset-out DATASET2`) MAPFAST-GNN over GRID.
A pick is the top output; epoch and configuration are chosen by validation speedup over always using the default
solver. --folds K: choose on pooled out-of-fold outputs, test picks average the K networks
(--networks: the first n); --group scenario|map keeps each scenario file or map in one fold. --latency (tools/latency.py):
the selector's seconds on every instance count in its runtime.
'''
import argparse
import glob
import itertools
import json
import math
import os
import pickle
import random
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.special import log_ndtr

from gnn import SolverGNN, collate, graph_size
from utils import read_config, selector_seconds

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
from movingai import map_name, scen_name

# edges: 'ends' links agents to their start and goal, 'paths' also to their path cells. loss: 'ce' (fastest solver),
# 'soft' (cross-entropy with soft labels), 'runtime' (log seconds), 'censored' (their distribution; see training_loss)
GRID = {
	'kind': ['sage'],
	'hidden': [128],
	'layers': [4],
	'lr': [1e-3],
	'edges': ['ends', 'paths'],
	'loss': ['ce', 'runtime', 'censored', 'soft'],
}
# a solver's soft label is proportional to (1 + seconds) ^ (-1 / SOFT_TEMPERATURE): 10% slower weighs about 0.4
SOFT_TEMPERATURE = 0.1
GROUPS = {None: lambda name: name, 'scenario': scen_name, 'map': map_name}

def configurations():
	return [dict(zip(GRID, values)) for values in itertools.product(*GRID.values())]

def config_name(config):
	return '{kind}_h{hidden}_l{layers}_lr{lr:g}_{edges}_{loss}'.format(**config)

def split(dataset):
	'''main.py's split. Returns (train, valid, test, config, yaml_details).'''
	from MAPFAST import MAPFAST
	config = read_config(dataset)
	with open(config['yaml_details']) as f:
		yaml_details = json.load(f)
	random.seed(42)
	train, test, valid = MAPFAST('cpu', yaml_details, None, config['mapping']).get_train_valid_test_list()
	strip = lambda names: [n[:n.rindex('_')] for n in names]
	return strip(train), strip(valid), strip(test), config, yaml_details

def solver_times(yaml_details, names, solvers, timeout):
	times = np.array([[yaml_details[n][s] for s in solvers] for n in names], dtype=np.float64)
	return np.where(times == -1, timeout, times)

def censored_parameters(outputs):
	'''Network outputs -> (mean, standard deviation) of each solver's log(1 + seconds).'''
	mean, raw = outputs.chunk(2, dim=1)
	return mean, F.softplus(raw) + 0.01

def training_loss(outputs, names, data, loss):
	if loss == 'ce':
		return F.cross_entropy(outputs, torch.from_numpy(data['labels'](names)).to(outputs.device))
	times = torch.from_numpy(data['times'](names)).float().to(outputs.device)
	target = torch.log1p(times)
	timed_out = times >= data['timeout']
	if loss == 'soft':
		return F.cross_entropy(outputs, F.softmax(-target / SOFT_TEMPERATURE, dim=1))
	if loss == 'runtime':
		# outputs are -log(1 + predicted seconds), so argmax is the fastest; a timeout is only a lower bound
		error = -outputs - target
		return (torch.where(timed_out, error.clamp(max=0), error) ** 2).mean()
	# censored: Gaussian negative log-likelihood of log(1 + seconds) (Tobit); a timeout scores P(Y > log(1 + timeout))
	mean, std = censored_parameters(outputs)
	z = (target - mean) / std
	return torch.where(timed_out, -log_ndtr(-z), z ** 2 / 2 + std.log()).mean()

def decision_scores(outputs, loss, timeout):
	'''Per solver, higher is better. censored: -log(1 + expected seconds, capped at the timeout), so risky picks lose.'''
	if loss != 'censored':
		return outputs
	mean, std = censored_parameters(torch.from_numpy(outputs).double())
	cap = math.log1p(timeout)
	# E[min(e^Y, e^cap)] for Y ~ N(mean, std^2), in log space
	below = mean + std ** 2 / 2 + log_ndtr((cap - mean - std ** 2) / std)
	return -torch.logaddexp(below, cap + log_ndtr((mean - cap) / std)).numpy()

def batches(names, data, batch_size, max_nodes):
	runs, nodes = [[]], 0
	for name in names:
		size = data['size'](name)
		if runs[-1] and (len(runs[-1]) == batch_size or nodes + size > max_nodes):
			runs.append([])
			nodes = 0
		runs[-1].append(name)
		nodes += size
	return runs

def predict(net, names, data, args):
	'''Returns (outputs, seconds per instance).'''
	net.eval()
	outputs = []
	start = time.perf_counter()
	with torch.inference_mode():
		for run in batches(names, data, args.batch_size, args.max_nodes):
			outputs.append(net(*data['collate'](run), len(run)).cpu().numpy())
	return np.concatenate(outputs), (time.perf_counter() - start) / max(len(names), 1)

def score(picks, names, data, selector=True):
	'''Minutes, speedup over always the default solver, accuracy. selector: the picks' selection seconds count (not for a solver or the oracle).'''
	times = data['times'](names)
	seconds = data['overhead'](names).sum() if selector else 0.
	runtime = (times[np.arange(len(names)), picks].sum() + seconds) / 60
	return {'runtime': float(runtime), 'speedup': float(times[:, data['default']].sum() / 60 / runtime),
			'accuracy': float((picks == data['labels'](names)).mean()), 'selector_minutes': float(seconds / 60)}

def folds(train_names, valid_names, k, group=None):
	'''(train, valid) per fold; k = 1 is main.py's split. group: instances with the same GROUPS key share a fold.'''
	if k == 1:
		return [(train_names, valid_names)]
	pool = sorted(train_names + valid_names)
	random.Random(42).shuffle(pool)
	key = GROUPS[group]
	fold = {g: j % k for j, g in enumerate(dict.fromkeys(map(key, pool)))}
	return [([n for n in pool if fold[key(n)] != i], [n for n in pool if fold[key(n)] == i]) for i in range(k)]

def fit(train_names, valid_names, test_names, data, graphs, config, args, device):
	'''Returns per-epoch valid/test outputs and loss, inference seconds and parameter count.'''
	globs = np.stack([graphs['instances'][n]['glob'] for n in train_names]).astype(np.float64)
	global_stats = (globs.mean(0).astype(np.float32), (globs.std(0) + 1e-6).astype(np.float32))
	reach = config['layers'] + 1 if config['kind'] == 'sage' else None
	data = {**data, 'collate': lambda names: collate(names, graphs, device, global_stats, config['edges'] == 'paths', reach)}

	random.seed(42)
	np.random.seed(42)
	torch.manual_seed(42)
	outputs_per_solver = 2 if config['loss'] == 'censored' else 1
	net = SolverGNN(len(graphs['node_features']), len(graphs['global_features']), outputs_per_solver * len(data['solvers']),
					config['kind'], config['hidden'], config['layers'], args.dropout).to(device)
	optimizer = torch.optim.AdamW(net.parameters(), lr=config['lr'], weight_decay=args.weight_decay)
	order = list(train_names)
	random.shuffle(order)
	runs = batches(order, data, args.batch_size, args.max_nodes)
	schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, config['lr'], total_steps=args.epochs * len(runs))

	result = {'valid': [], 'test': [], 'loss': []}
	states = []
	for epoch in range(args.epochs):
		net.train()
		random.shuffle(runs)
		total = 0.
		for names in runs:
			loss = training_loss(net(*data['collate'](names), len(names)), names, data, config['loss'])
			optimizer.zero_grad()
			loss.backward()
			optimizer.step()
			schedule.step()
			total += loss.item() * len(names)
		valid_outputs = decision_scores(predict(net, valid_names, data, args)[0], config['loss'], data['timeout'])
		test_outputs, seconds = predict(net, test_names, data, args)
		test_outputs = decision_scores(test_outputs, config['loss'], data['timeout'])
		result['valid'].append(valid_outputs)
		result['test'].append(test_outputs)
		result['loss'].append(total / len(order))
		if args.save_networks:
			states.append({k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
		valid = score(valid_outputs.argmax(1), valid_names, data)
		print('Epoch {} | loss {:.4f} | validation: speedup {:.4f} over always {} | accuracy {:.4f}'.format(
			epoch, total / len(order), valid['speedup'], data['solvers'][data['default']], valid['accuracy']), flush=True)
	networks = {'states': states, 'global_stats': [torch.from_numpy(a) for a in global_stats], 'config': config, 'solvers': data['solvers']} if states else {}
	return {**{k: np.array(v) for k, v in result.items()}, 'seconds': seconds,
			'parameters': sum(p.numel() for p in net.parameters())}, networks

def train(args):
	configs = {config_name(c): c for c in configurations()}
	config = dict(configs.get(args.config_index) or configurations()[int(args.config_index)])
	for setting in args.set:
		key, value = setting.split('=')
		config[key] = type(config[key])(value)
	name = config_name(config)
	out = os.path.join(args.out, name)
	os.makedirs(out, exist_ok=True)
	device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
	print('Configuration {}: {} on {}'.format(args.config_index, name, device), flush=True)

	train_names, valid_names, test_names, dataset_config, yaml_details = split(args.dataset)
	graphs = None
	if not args.rescore:
		graph_file = args.graphs or os.path.join(args.dataset, 'graphs.pkl')
		with open(graph_file, 'rb') as f:
			graphs = pickle.load(f)
		missing = [n for n in train_names + valid_names + test_names if n not in graphs['instances']]
		if missing:
			raise SystemExit('{} instances have no graph in {}, e.g. {}'.format(len(missing), graph_file, missing[0]))
	if args.limit:
		train_names, valid_names, test_names = train_names[:args.limit], valid_names[:args.limit // 8], test_names[:args.limit // 8]
	mapping = dataset_config['mapping']
	solvers = sorted(mapping, key=mapping.get)
	timeout = dataset_config['timeout']

	time_rows = dict(zip(yaml_details, solver_times(yaml_details, list(yaml_details), solvers, timeout)))
	data = {
		'solvers': solvers,
		'timeout': timeout,
		'size': lambda name: graph_size(name, graphs),
		'times': lambda names: np.stack([time_rows[n] for n in names]),
		'labels': lambda names: np.array([mapping[yaml_details[n]['SOLVER']] for n in names]),
	}
	parts = folds(train_names, valid_names, args.folds, args.group)
	valid_names = [n for _, valid in parts for n in valid]
	# default: the single solver with the lowest training runtime
	data['default'] = int(data['times']([n for train, _ in parts for n in train]).sum(0).argmin())
	networks = min(args.networks or len(parts), len(parts))
	overhead = selector_seconds(args.latency, networks) if args.latency else None
	data['overhead'] = lambda names: np.array([overhead[n] for n in names]) if overhead else np.zeros(len(names))
	baseline = {'solver': solvers[data['default']], **score(np.full(len(valid_names), data['default']), valid_names, data, False)}
	oracle = score(data['labels'](valid_names), valid_names, data, False)

	fits = []
	for i, (fold_train, fold_valid) in enumerate(parts):
		if args.fold and args.fold != i + 1:
			continue
		path = os.path.join(out, 'fold{}of{}.npz'.format(i + 1, len(parts)))
		weights = path[:-4] + '.pt'
		if os.path.exists(path) and np.load(path)['loss'].shape == (args.epochs,) and (not args.save_networks or os.path.exists(weights)):
			print('Fold {}/{}: done before ({})'.format(i + 1, len(parts), path), flush=True)
		elif args.rescore:
			raise SystemExit('{} is not trained (--rescore never trains)'.format(path))
		else:
			print('Fold {}/{}: training on {}, validating on {} instances'.format(
				i + 1, len(parts), len(fold_train), len(fold_valid)), flush=True)
			# atomic, so a killed job leaves no truncated fold to resume from
			outputs, networks = fit(fold_train, fold_valid, test_names, data, graphs, config, args, device)
			if networks:
				torch.save(networks, weights + '.tmp')
				os.replace(weights + '.tmp', weights)
			np.savez(path + '.tmp.npz', **outputs)
			os.replace(path + '.tmp.npz', path)
		fits.append(dict(np.load(path)))
	if args.fold:
		return

	valid_outputs = np.concatenate([f['valid'] for f in fits], axis=1)
	history = []
	for epoch in range(args.epochs):
		valid = score(valid_outputs[epoch].argmax(1), valid_names, data)
		history.append({'epoch': epoch, 'train_loss': float(np.mean([f['loss'][epoch] for f in fits])),
						**{'valid_' + k: v for k, v in valid.items()}})
	best = {k: v for k, v in max(history, key=lambda h: (h['valid_speedup'], h['valid_accuracy'])).items()
			if k != 'train_loss'}
	best['valid_speedup_folds'] = [score(f['valid'][best['epoch']].argmax(1), valid, data)['speedup']
								   for f, (_, valid) in zip(fits, parts)]
	picks = np.mean([f['test'][best['epoch']] for f in fits[:networks]], axis=0).argmax(1)
	test = score(picks, test_names, data)
	# seconds: the selector's, which tools/plots.py adds to the runtime
	predictions = {n + '_0': {'best': [int(p), mapping[yaml_details[n]['SOLVER']]], 'seconds': float(s)}
				   for n, p, s in zip(test_names, picks, data['overhead'](test_names))}
	with open(os.path.join(out, 'predictions.json'), 'w') as f:
		json.dump(predictions, f)
	results = {'name': name, 'config': config, **best, **{'test_' + k: v for k, v in test.items()},
			   'inference_ms_per_instance': 1000 * float(sum(f['seconds'] for f in fits)),
			   'parameters': int(fits[0]['parameters']), 'solvers': solvers, 'baseline': baseline, 'oracle': oracle,
			   'history': history, 'folds': len(parts), 'networks': networks, 'latency': args.latency, 'group': args.group, 'train': len(parts[0][0]), 'valid': len(valid_names),
			   'test': len(test_names)}
	with open(os.path.join(out, 'results.json'), 'w') as f:
		json.dump(results, f, indent='\t')
	print('Best epoch {epoch} | validation speedup {valid_speedup:.4f} | test speedup '
		  '{test_speedup:.4f}, accuracy {test_accuracy:.4f}, selector {test_selector_minutes:.1f} min'.format(**results), flush=True)

def select(args):
	results = []
	for path in sorted(glob.glob(os.path.join(args.out, '*', 'results.json'))):
		with open(path) as f:
			results.append(json.load(f))
	suffix, planned = '', configurations()
	if args.where:
		key, value = args.where.split('=')
		results = [r for r in results if str(r['config'][key]) == value]
		planned = [c for c in planned if str(c[key]) == value]
		suffix = '_' + value
	if not results:
		raise SystemExit('no results.json in {}{}'.format(args.out, ' with ' + args.where if args.where else ''))
	results.sort(key=lambda r: (r['valid_speedup'], r['valid_accuracy']), reverse=True)
	baseline = results[0]['baseline']
	lines = ['# MAPFAST-GNN hyperparameter sweep' + (' ({})'.format(args.where) if args.where else ''), '',
			 '{} of {} configurations finished, ranked by validation speedup over always using {} (the test columns are '
			 'only reported; with k-fold cross-validation, the folds\' range is in brackets). Runtimes include the selector\'s '
			 'own time on every instance where measured (`latency`). Validation: always {} '
			 '{:.1f} min, perfect selector {:.1f} min.'.format(
				 len(results), len(planned), baseline['solver'], baseline['solver'], baseline['runtime'],
				 results[0]['oracle']['runtime']), '',
			 '| Rank | Configuration | Epoch | Networks | Val. speedup | Val. accuracy | Test speedup | Test accuracy | Test selector (min) | Latency |',
			 '|---|---|---|---|---|---|---|---|---|---|']
	for i, r in enumerate(results):
		folds = r.get('valid_speedup_folds', [])
		spread = ' ({:.3f}–{:.3f})'.format(min(folds), max(folds)) if len(folds) > 1 else ''
		lines.append('| {} | `{}` | {} | {} | {:.4f}{} | {:.4f} | {:.4f} | {:.4f} | {:.1f} | {} |'.format(
			i + 1, r['name'], r['epoch'], r.get('networks', r.get('folds', 1)), r['valid_speedup'],
			spread, r['valid_accuracy'], r['test_speedup'], r['test_accuracy'], r.get('test_selector_minutes', 0),
			os.path.basename(r.get('latency') or 'none')))
	with open(os.path.join(args.out, 'summary{}.md'.format(suffix)), 'w') as f:
		f.write('\n'.join(lines) + '\n')
	print('\n'.join(lines[2:6 + min(10, len(results))]))
	best = results[0]
	print('Best: {} (validation speedup {:.4f}, test speedup {:.4f})'.format(best['name'], best['valid_speedup'], best['test_speedup']))
	if args.dataset_out:
		target = read_config(args.dataset_out)['prediction_output']
		shutil.copy(os.path.join(args.out, best['name'], 'predictions.json'), target)
		print('wrote', target)

if __name__ == '__main__':
	parser = argparse.ArgumentParser(description='Train and select MAPFAST-GNN')
	commands = parser.add_subparsers(dest='command', required=True)
	commands.add_parser('list', help='Print the number of hyperparameter configurations')
	p = commands.add_parser('train', help='Train one hyperparameter configuration')
	p.add_argument('dataset', help='Dataset folder, e.g. datasets/movingai_10-500-agents_300s/eight-solvers')
	p.add_argument('--config-index', required=True, help='Configuration to train: 0 to list - 1, or its name')
	p.add_argument('--out', required=True, help='Sweep folder; the configuration writes to <out>/<configuration>/')
	p.add_argument('--set', action='append', default=[], metavar='KEY=VALUE', help='Override a GRID value of the '
				   'configuration, e.g. hidden=64 (repeatable)')
	p.add_argument('--graphs', default=None, help='Graph file (default: <dataset>/graphs.pkl)')
	p.add_argument('--epochs', type=int, default=40)
	p.add_argument('--batch-size', type=int, default=32)
	p.add_argument('--max-nodes', type=int, default=100000, help='Most nodes in a batch (default 100000)')
	p.add_argument('--dropout', type=float, default=0.1)
	p.add_argument('--weight-decay', type=float, default=1e-4)
	p.add_argument('--limit', type=int, default=None, help='Only train on the first n training instances (a test)')
	p.add_argument('--folds', type=int, default=1, help='Folds of k-fold cross-validation (default 1: main.py\'s '
				   'validation set)')
	p.add_argument('--rescore', action='store_true', help='Only score the trained folds again; fail if one is missing')
	p.add_argument('--latency', default=None, help='tools/latency.py file: count the selector\'s seconds on every instance')
	p.add_argument('--networks', type=int, default=None, help='Networks averaged for the test picks (default: all folds\')')
	p.add_argument('--save-networks', action='store_true', help='Also save each fold\'s network after every epoch '
				   '(fold<i>of<K>.pt, read by tools/selector.py)')
	p.add_argument('--fold', type=int, default=None, help='Only train fold i (1-based) and stop')
	p.add_argument('--group', choices=['scenario', 'map'], default=None, help='Keep each scenario file or map in one '
				   'fold (default: split instances)')
	p = commands.add_parser('select', help='Rank the trained configurations and keep the best')
	p.add_argument('out', help='Sweep folder')
	p.add_argument('--dataset-out', default=None, help='Dataset folder whose prediction_output gets the best test predictions')
	p.add_argument('--where', default=None, help='Only rank the configurations with KEY=VALUE, e.g. edges=paths; writes '
				   'summary_<VALUE>.md')
	args = parser.parse_args()

	if args.command == 'list':
		print(len(configurations()))
	elif args.command == 'train':
		train(args)
	else:
		select(args)

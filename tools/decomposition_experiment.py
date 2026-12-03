'''
Independence detection experiments (tools/decompose.py) on MovingAI instances, sharded and resumable like MAPF
Benchmarking's experiment.py. Each (instance, method) runs alone, with up to --workers solvers at once; its seconds are
wall clock from reading the files to a validated solution, including the selector. `whole` solves nothing: the policy's
pick for the whole instance, with its benchmarked time (--results); policy `portfolio`: every solver at once, the first
to finish. `groups` times every solver on sub-instances PID makes, against the selector's picks.

	python tools/decomposition_experiment.py instances OUT --dataset D --results RESULTS.csv
	python tools/decomposition_experiment.py run OUT --methods whole pid standley --selector W.pt --epoch 32 --shard 0 --shards 40
	python tools/decomposition_experiment.py calibrate OUT --shard 0 --shards 8
	python tools/decomposition_experiment.py fit OUT                # calibration -> npc_correction.json
	python tools/decomposition_experiment.py groups OUT --selector W.pt --epoch 32 --shard 0 --shards 20
	python tools/decomposition_experiment.py merge OUT
'''
import time
START = time.perf_counter()
import argparse
import concurrent.futures
import csv
import glob
import json
import math
import os
import random
import re
import sys
import zlib

import numpy as np

from decompose import METHODS, Context, Instance, Unsolved, collision_graph, conflicts, mdd, probabilistic_groups, sample_paths, validate
from movingai import agent_count, map_family, map_name, scen_name

COLUMNS = ['instance', 'set', 'method', 'policy', 'solved', 'reason', 'seconds', 'decompose', 'select', 'solve', 'solves',
		   'groups', 'rounds', 'replanned', 'max_group', 'soc', 'makespan', 'picks', 'avoided', 'winner']
# bin edges of the naive collision probability for choosing calibration pairs
BINS = [0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8]
# solvers whose plans are not valid MAPF solutions (swap conflicts), left out of the portfolio
INVALID = ('mapf_prioritized_sipp',)
CALIBRATION = ['instance', 'family', 'agents', 'size_a', 'size_b', 'expected', 'naive', 'empirical', 'samples', 'sampler']

def files(benchmarks, name):
	m = map_name(name)
	return os.path.join(benchmarks, m, m + '.map'), os.path.join(benchmarks, m, scen_name(name) + '.scen'), agent_count(name)

def seed(name):
	return zlib.crc32(name.encode())

def read_rows(paths, key):
	rows = {}
	for path in paths:
		if os.path.exists(path):
			with open(path, newline='') as f:
				rows.update((key(r), r) for r in csv.DictReader(f))
	return rows

def append(path, columns, row):
	new = not os.path.exists(path)
	with open(path, 'a', newline='') as f:
		writer = csv.DictWriter(f, columns)
		if new:
			writer.writeheader()
		writer.writerow(row)

def read_results(path):
	'''{instance: {solver: (seconds or None, cost)}} of MAPF Benchmarking's results.csv.'''
	results = {}
	with open(path, newline='') as f:
		for row in csv.DictReader(f):
			results.setdefault(row['map'], {})[row['solver']] = (float(row['seconds']) if row['seconds'] else None, row['cost'])
	return results

def stratified(names, count, rng):
	'''`count` names, taking maps in turn.'''
	by_map = {}
	for name in rng.sample(sorted(names), len(names)):
		by_map.setdefault(map_name(name), []).append(name)
	chosen = []
	while len(chosen) < count and any(by_map.values()):
		for names in by_map.values():
			if names and len(chosen) < count:
				chosen.append(names.pop())
	return chosen

def make_instances(args):
	'''instances.csv: the dataset's test instances and --large ones of >= 250 agents its solvers did not solve; --ablation of them are
	also used for the ablations and the calibration.'''
	sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models'))
	from train_gnn import split
	_, _, test, config, _ = split(args.dataset)
	test = [n if n.endswith('.yaml') else n + '.yaml' for n in test]
	results = read_results(args.results)
	# unsolved by the dataset's portfolio (mapf_prioritized_sipp, not optimal, solves many)
	unsolved = [n for n, runs in results.items() if agent_count(n) >= 250 and
				all(runs.get(s, (None,))[0] is None for s in config['mapping'])]
	rng = random.Random(42)
	large = stratified(unsolved, args.large, rng)
	ablation = set(stratified(test, args.ablation - args.ablation // 4, rng) + large[:args.ablation // 4])
	os.makedirs(args.out, exist_ok=True)
	with open(os.path.join(args.out, 'instances.csv'), 'w', newline='') as f:
		writer = csv.writer(f)
		writer.writerow(['instance', 'set', 'ablation'])
		writer.writerows([n, s, int(n in ablation)] for names, s in ((test, 'test'), (large, 'large')) for n in names)
	print('{} test, {} large ({} unsolved), {} for ablations'.format(len(test), len(large), len(unsolved), len(ablation)))

def solver_runner(benchmarking):
	'''run(scen_file, solver, timeout) -> MAPF Benchmarking's result (None if unsolved) for the scenario's agents.'''
	sys.path.insert(0, benchmarking)
	from tools import reloc_wrappers, standard_benchmark_converter
	from tools.solve_and_visualize import MOVINGAI_SOLVERS, solve

	def run(scen_file, solver, timeout):
		'''solver: a MAPF Benchmarking solver, or ecbs:W for ECBS with suboptimality factor W.'''
		solver, _, w = solver.partition(':')
		with open(scen_file) as f:
			n = sum(1 for line in f) - 1
		if solver in MOVINGAI_SOLVERS:
			problem = (scen_file, n)
		else:
			problem = standard_benchmark_converter.convert(scen_file, os.path.join(os.path.dirname(scen_file), 'sub.map'), n,
														   scen_file[:-5] + '.yaml')
		try:
			return solve(problem, solver, w=float(w or 1), timeout=timeout, quiet=True, report=False)[0]
		finally:
			if solver == 'reloc' and os.path.exists(reloc_wrappers.cpf_file(scen_file, n)):
				os.remove(reloc_wrappers.cpf_file(scen_file, n))
	return run

def whole(name, args, policy, results):
	'''The policy's pick for the whole instance and its benchmarked seconds (a failure: the limit).'''
	start = time.perf_counter()
	solver = policy
	if policy == 'portfolio':
		times = {s: t for s, (t, _) in results.get(name, {}).items() if t is not None and s not in INVALID}
		solver = min(times, key=times.get) if times else 'none'
	elif not isinstance(policy, str):
		map_file, scen_file, n = files(args.benchmarks, name)
		instance = Instance.load(map_file, scen_file, n)
		solver = policy.pick(instance, [list(range(n))])[0]
	select = time.perf_counter() - start
	seconds, cost = results.get(name, {}).get(solver, (None, ''))
	return {'solved': int(seconds is not None), 'reason': '' if seconds is not None else 'timeout',
			'seconds': select + (seconds if seconds is not None else args.timeout), 'select': select, 'solves': 1,
			'groups': 1, 'max_group': agent_count(name), 'soc': cost, 'picks': json.dumps({solver: 1})}

def run_one(name, method, args, policy, run_solver, workdir):
	function, options = METHODS[method]
	context = Context(policy, args.timeout, args.workers, seed(name), workdir, run_solver)
	row = {}
	try:
		instance = Instance.load(*files(args.benchmarks, name))
		plans = function(context, instance, **{**options, **dict(args.option)})
		row['soc'], row['makespan'] = validate(instance, plans)
		# a race ends when its first solution is found
		seconds = (context.end or time.perf_counter()) - context.start
		if seconds > args.timeout:
			raise Unsolved('timeout')
		row.update(solved=1, reason='', seconds=seconds)
	except Unsolved as failure:
		row.update(solved=0, reason=str(failure), seconds=args.timeout, soc='', makespan='')
	return {**row, **{k: round(v, 6) if isinstance(v, float) else v for k, v in context.stats.items()},
			'picks': json.dumps(context.picks)}

def run(args):
	instances = read_rows([os.path.join(args.out, 'instances.csv')], lambda r: r['instance'])
	tasks = [(name, method) for name, row in instances.items() for method in args.methods
			 if method in args.main or row['ablation'] == '1']
	# a fixed shuffle: every shard's finished part is a sample of all instances, so partial results are representative
	random.Random(0).shuffle(tasks)
	mine = tasks[args.shard::args.shards]
	shard = '{}{}'.format(args.shard, args.tag)
	path = os.path.join(args.out, 'shards', 'shard{}.csv'.format(shard))
	os.makedirs(os.path.dirname(path), exist_ok=True)
	done = {k: r for k, r in read_rows([path], lambda r: (r['instance'], r['method'], r['policy'])).items()
			if not (args.retry and r['reason'] == 'killed')}
	policy, name = args.policy, args.policy
	if args.selector:
		from selector import Selector
		import torch
		torch.set_num_threads(1)
		policy, name = Selector(args.selector, args.epoch), 'selector'
	with open(os.path.join(args.out, 'shards', 'startup{}_{}.json'.format(shard, name)), 'w') as f:
		json.dump({'startup': time.perf_counter() - START}, f)
	results = read_results(args.results) if args.results else {}
	run_solver = solver_runner(args.benchmarking)
	workdir = os.path.join(args.scratch or args.out, 'work{}'.format(shard))
	os.makedirs(workdir, exist_ok=True)
	todo = [(n, m) for n, m in mine if (n, m, name) not in done]
	print('shard {}/{}: {} tasks, {} done before'.format(args.shard, args.shards, len(mine), len(mine) - len(todo)), flush=True)
	for i, (instance, method) in enumerate(todo):
		row = whole(instance, args, policy, results) if method == 'whole' else \
			run_one(instance, method, args, policy, run_solver, workdir)
		append(path, COLUMNS, {'instance': instance, 'set': instances[instance]['set'], 'method': method, 'policy': name,
							   **{k: row.get(k, '') for k in COLUMNS[4:]}})
		print('{}/{} {} {}: {} in {:.2f} s'.format(i + 1, len(todo), instance, method, 'solved' if row['solved'] else row['reason'],
												 row['seconds']), flush=True)

def joint_samples(instance, group, diagrams, count, rng, solve, tries=50):
	"""(solutions of a group, sampler): `count` uniformly random ones among those where every agent takes a shortest
	path (independent shortest paths, kept if they do not conflict), else count // 5 from a solver with the agents in
	random order (Algorithm 4's randomized solver)."""
	accepted = []
	for _ in range(tries):
		paths = [sample_paths(instance, a, count, rng, diagrams[a]) for a in group]
		for k in range(count):
			plan = [p[k] for p in paths]
			if len(group) == 1 or not len(conflicts(plan, np.arange(len(group)))[0]):
				accepted.append(plan)
		if len(accepted) >= count:
			return accepted[:count], 'uniform'
	solutions = []
	for _ in range(count // 5):
		try:
			plans = solve(group, rng.permutation(group))
		except Unsolved:
			continue
		solutions.append([plans[a] for a in group])
	return solutions, 'solver'

def calibrate(args):
	'''Naive collision probability of pairs of PID's groups (of at most --max-group agents) against the frequency of
	conflicts between their sampled solutions.'''
	instances = [n for n, r in read_rows([os.path.join(args.out, 'instances.csv')], lambda r: r['instance']).items()
				 if r['ablation'] == '1']
	path = os.path.join(args.out, 'shards', 'calibration{}.csv'.format(args.shard))
	os.makedirs(os.path.dirname(path), exist_ok=True)
	run_solver = solver_runner(args.benchmarking)
	workdir = os.path.join(args.scratch or args.out, 'calibration{}'.format(args.shard))
	os.makedirs(workdir, exist_ok=True)
	done = {r['instance'] for r in read_rows([path], lambda r: (r['instance'], r['size_a'], r['size_b'], r['expected'])).values()}
	for name in instances[args.shard::args.shards]:
		if name in done:
			continue
		rng = np.random.default_rng(seed(name))
		try:
			instance = Instance.load(*files(args.benchmarks, name))
			diagrams = [mdd(instance, a) for a in range(len(instance.agents))]
		except Unsolved:
			continue
		expected = collision_graph(instance, diagrams)
		groups = probabilistic_groups(expected, 'louvain', args.epsilon, 1., rng)
		group_of = np.empty(len(instance.agents), dtype=np.int64)
		for k, g in enumerate(groups):
			group_of[g] = k
		between = expected.tocoo()
		weight = {}
		for a, b, e in zip(between.row, between.col, between.data):
			i, j = group_of[a], group_of[b]
			if i < j and max(len(groups[i]), len(groups[j])) <= args.max_group:
				weight[i, j] = weight.get((i, j), 0.) + e
		# about as many pairs from each range of naive probabilities, so the calibration covers [0, 1]
		pairs = sorted(weight)
		bins = np.digitize([1 - math.exp(-weight[p]) for p in pairs], BINS)
		pairs = [pairs[i] for k in range(len(BINS) + 1) for i in rng.permutation(np.flatnonzero(bins == k))[:-(-args.pairs // (len(BINS) + 1))]]
		context = Context(args.policy, math.inf, 1, seed(name), workdir, run_solver)
		solve = lambda group, order: context.solve_group(instance, group, args.policy, order)
		samples = {k: joint_samples(instance, groups[k], diagrams, args.samples, rng, solve) for k in {k for p in pairs for k in p}}
		for i, j in pairs:
			(x_plans, x_sampler), (y_plans, y_sampler) = samples[i], samples[j]
			count = min(len(x_plans), len(y_plans))
			hits = sum(len(conflicts(x + y, np.repeat([0, 1], [len(x), len(y)]))[0]) > 0
					   for x, y in zip(x_plans[:count], y_plans[:count]))
			append(path, CALIBRATION, {'instance': name, 'family': map_family(name), 'agents': len(instance.agents),
									   'size_a': len(groups[i]), 'size_b': len(groups[j]), 'expected': weight[i, j],
									   'naive': 1 - math.exp(-weight[i, j]), 'empirical': hits / count if count else '',
									   'samples': count, 'sampler': x_sampler if x_sampler == y_sampler else 'mixed'})
		print(name, len(pairs), 'pairs', flush=True)

def fit(args):
	'''npc_correction.json: isotonic regression (pool adjacent violators) of the empirical on the naive probability.'''
	pairs = sorted((float(r['naive']), float(r['empirical'])) for r in read_rows(
		[os.path.join(args.out, 'calibration.csv')], lambda r: (r['instance'], r['size_a'], r['size_b'], r['expected'])).values()
		if r['empirical'] != '' and math.isfinite(float(r['naive'])))
	blocks = []  # [mean, weight, last naive]
	for naive, empirical in pairs:
		blocks.append([empirical, 1, naive])
		while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
			(m1, w1, _), (m2, w2, x) = blocks[-2], blocks.pop()
			blocks[-1] = [(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, x]
	knots = {'naive': [0.] + [x for _, _, x in blocks] + [1.], 'corrected': [0.] + [m for m, _, _ in blocks] + [1.]}
	with open(os.path.join(args.out, 'npc_correction.json'), 'w') as f:
		json.dump(knots, f)
	print('fit on {} pairs: {} steps'.format(len(pairs), len(blocks)))

def groups(args):
	'''groups.csv: every portfolio solver on up to --pairs of PID's groups (>= 2 agents) per ablation instance, with
	the selector's pick and predicted seconds; --repick NAME: only the selector's picks of the same groups, in
	picks_NAME.csv (groups.csv's seconds are reused).'''
	from selector import Selector
	import torch
	torch.set_num_threads(1)
	selector = Selector(args.selector, args.epoch)
	instances = [n for n, r in read_rows([os.path.join(args.out, 'instances.csv')], lambda r: r['instance']).items()
				 if r['ablation'] == '1']
	timed = read_rows([os.path.join(args.out, 'groups.csv')], lambda r: (r['instance'], r['group'])) if args.repick else {}
	if args.repick:
		instances = [n for n in instances if (n, '0') in timed]
	path = os.path.join(args.out, 'shards', '{}{}.csv'.format('picks_' + args.repick if args.repick else 'groups', args.shard))
	os.makedirs(os.path.dirname(path), exist_ok=True)
	done = {r['instance'] for r in read_rows([path], lambda r: (r['instance'], r['group'])).values()}
	run_solver = solver_runner(args.benchmarking)
	workdir = os.path.join(args.scratch or args.out, 'groups{}'.format(args.shard))
	os.makedirs(workdir, exist_ok=True)
	columns = ['instance', 'group', 'agents', 'pick', 'predicted'] + ([] if args.repick else list(selector.solvers))
	for name in instances[args.shard::args.shards]:
		if name in done:
			continue
		rng = np.random.default_rng(seed(name))
		try:
			instance = Instance.load(*files(args.benchmarks, name))
			chosen = [g for g in probabilistic_groups(collision_graph(instance), 'louvain', args.epsilon, 1., rng) if len(g) > 1]
		except Unsolved:
			continue
		chosen = [chosen[i] for i in rng.permutation(len(chosen))[:args.pairs]]
		if not chosen:
			continue
		picks, predicted = selector.pick(instance, chosen), selector.predict(instance, chosen)
		if args.repick:
			for k, (group, pick, seconds) in enumerate(zip(chosen, picks, predicted)):
				assert timed[name, str(k)]['agents'] == str(len(group)), 'not the groups of groups.csv: ' + name
				append(path, columns, {'instance': name, 'group': k, 'agents': len(group), 'pick': pick, 'predicted': seconds})
			print(name, len(chosen), 'groups', flush=True)
			continue
		def timed(group, solver):
			'''Seconds of one solver on a group ('' if unsolved), all solvers of a group at once like the benchmark.'''
			start = time.perf_counter()
			try:
				Context(solver, args.timeout, 1, seed(name), workdir, run_solver).solve_group(instance, group, solver, group)
				return round(time.perf_counter() - start, 6)
			except Unsolved:
				return ''
		with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
			for k, (group, pick, seconds) in enumerate(zip(chosen, picks, predicted)):
				times = dict(zip(selector.solvers, pool.map(lambda solver: timed(group, solver), selector.solvers)))
				append(path, columns, {'instance': name, 'group': k, 'agents': len(group), 'pick': pick, 'predicted': seconds, **times})
		print(name, len(chosen), 'groups', flush=True)

def merge(args):
	'''results.csv (the selector's start-up spread over its runs in each shard) and calibration.csv.'''
	shards = os.path.join(args.out, 'shards')
	rows = []
	for path in sorted(glob.glob(os.path.join(shards, 'shard*.csv'))):
		shard = os.path.basename(path)[len('shard'):-len('.csv')]
		mine = list(read_rows([path], lambda r: (r['instance'], r['method'], r['policy'])).values())
		for policy in {r['policy'] for r in mine}:
			startup = os.path.join(shards, 'startup{}_{}.json'.format(shard, policy))
			share = json.load(open(startup))['startup'] / sum(r['policy'] == policy for r in mine) \
				if policy == 'selector' and os.path.exists(startup) else 0
			for r in mine:
				if r['policy'] == policy:
					r['seconds'] = float(r['seconds']) + share
		rows += mine
	with open(os.path.join(args.out, 'results.csv'), 'w', newline='') as f:
		writer = csv.DictWriter(f, COLUMNS)
		writer.writeheader()
		writer.writerows(sorted(rows, key=lambda r: (r['instance'], r['method'], r['policy'])))
	kinds = {'groups'} | {re.sub(r'\d+\.csv$', '', os.path.basename(p)) for p in glob.glob(os.path.join(shards, 'picks_*.csv'))}
	for kind in kinds:
		found = [r for path in sorted(glob.glob(os.path.join(shards, kind + '[0-9]*.csv'))) for r in csv.DictReader(open(path, newline=''))]
		if found:
			with open(os.path.join(args.out, kind + '.csv'), 'w', newline='') as f:
				writer = csv.DictWriter(f, list(found[0]))
				writer.writeheader()
				writer.writerows(found)
	calibration = [r for path in sorted(glob.glob(os.path.join(shards, 'calibration*.csv')))
				   for r in csv.DictReader(open(path, newline=''))]
	if calibration:
		with open(os.path.join(args.out, 'calibration.csv'), 'w', newline='') as f:
			writer = csv.DictWriter(f, CALIBRATION)
			writer.writeheader()
			writer.writerows(calibration)
	print('wrote {}/results.csv ({} runs), calibration.csv ({} pairs)'.format(args.out, len(rows), len(calibration)))

if __name__ == '__main__':
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument('command', choices=['instances', 'run', 'calibrate', 'fit', 'groups', 'merge'])
	parser.add_argument('out', help='Experiment folder')
	parser.add_argument('--benchmarks', default=os.path.expanduser('~/MAPF-Benchmarking/benchmarks'))
	parser.add_argument('--benchmarking', default=os.path.expanduser('~/MAPF-Benchmarking'), help='MAPF Benchmarking, for its solvers')
	parser.add_argument('--dataset', help='instances: dataset whose test split to use')
	parser.add_argument('--results', help='MAPF Benchmarking results.csv of the instances (instances; run: for whole)')
	parser.add_argument('--large', type=int, default=200, help='instances: unsolved instances of >= 250 agents to add')
	parser.add_argument('--ablation', type=int, default=300, help='instances: how many are also used for ablations')
	parser.add_argument('--methods', nargs='+', default=['whole', 'standley', 'layered', 'routing', 'pid'],
						help='whole or tools/decompose.py METHODS')
	parser.add_argument('--main', nargs='+', default=['whole', 'standley', 'layered', 'routing', 'pid'],
						help='methods run on every instance (the others: only on the ablation instances)')
	parser.add_argument('--option', nargs=2, action='append', default=[], metavar=('KEY', 'VALUE'),
						help='method option, e.g. epsilon 0.05 (numbers are read as floats)')
	parser.add_argument('--policy', default='bcp2', help='solver of every sub-instance (ecbs:W: ECBS with factor W), unless '
						'--selector (calibrate: the randomized solver; e.g. cbsh2_rtc_chbp)')
	parser.add_argument('--selector', nargs='+', default=None, help='train_gnn.py --save-networks file(s) (several: an '
						'ensemble): pick each sub-instance\'s solver')
	parser.add_argument('--repick', default=None, help='groups: only the picks of NAME\'s selector on groups.csv\'s groups')
	parser.add_argument('--epoch', type=int, default=None, help='epoch of the selector\'s network')
	parser.add_argument('--timeout', type=float, default=300)
	parser.add_argument('--workers', type=int, default=12, help='solvers running at once')
	parser.add_argument('--scratch', default=None, help='folder for sub-instance files (default: OUT)')
	parser.add_argument('--samples', type=int, default=100, help='calibrate: sampled solutions per group')
	parser.add_argument('--pairs', type=int, default=30, help='calibrate: group pairs per instance; groups: groups per instance')
	parser.add_argument('--epsilon', type=float, default=0.01, help='calibrate: PID\'s pruning threshold')
	parser.add_argument('--max-group', type=int, default=8, help='calibrate: largest group to sample solutions of')
	parser.add_argument('--retry', action='store_true', help='run: redo the runs whose solver was killed by a signal')
	parser.add_argument('--tag', default='', help='run: suffix of this run\'s shard files (arrays running at once)')
	parser.add_argument('--shard', type=int, default=0)
	parser.add_argument('--shards', type=int, default=1)
	args = parser.parse_args()
	args.option = [(k, float(v) if v.replace('.', '', 1).isdigit() else v) for k, v in args.option]
	{'instances': make_instances, 'run': run, 'calibrate': calibrate, 'fit': fit, 'groups': groups, 'merge': merge}[args.command](args)

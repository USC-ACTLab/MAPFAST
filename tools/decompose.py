'''
Independence detection for MAPF on top of a solver selector. A method returns every agent's plan (a cell per timestep;
agents stay at their goals); solver calls run in a Context that picks their solvers, times them and keeps the limit.

- `standley`: Standley's (2010) simple independence detection: agents start alone; the two groups of the earliest
  conflict are merged and solved together, one merge at a time.
- `layered`: LayeredMAPF (Yao et al.), reimplemented: each agent's path crossing the fewest other agents' starts and
  goals orders them (crossing a start: after that agent; a goal: before); strongly connected components of that order
  are the sub-instances, solved one after another in topological order, the others' starts (later) and goals (earlier)
  as obstacles.
- `routing`: no decomposition: every agent goes to a random free cell, then to its goal (two MAPF instances).
- `pid` (ours): groups from the naive collision probabilities of the agents' shortest paths (collision_graph), solved
  in parallel; conflicting groups are merged pairwise (or re-sampled once: restart) and solved again, every disjoint
  pair at once, until independent.
'''
import concurrent.futures
import math
import multiprocessing
import os
import subprocess
import tempfile
import threading
import time

import networkx as nx
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, identity, triu
from scipy.sparse.csgraph import connected_components, dijkstra, minimum_spanning_tree, shortest_path as distances
from scipy.sparse.linalg import spsolve

from build_graphs import map_graph, shortest_path
from movingai import load_map, load_scenario

# solvers of MAPF Benchmarking that read a MovingAI scenario (the others: its YAML)
MOVINGAI_SOLVERS = ('cbsh2_rtc', 'cbsh2_rtc_ch', 'cbsh2_rtc_bp', 'cbsh2_rtc_chbp', 'reloc', 'bcp1', 'bcp2')

class Unsolved(Exception):
	'''Why an instance failed: timeout, no solution, killed, crashed or invalid.'''

class Instance:
	'''A grid (True: obstacle) and agents [(start, goal)] as (row, col); cells are numbered like build_graphs'.'''
	def __init__(self, obstacles, agents):
		self.obstacles, self.agents = obstacles, agents
		self.node, self.graph, self.adjacency = map_graph(obstacles)
		self.cells = self.graph['cells']
		self.coords = np.argwhere(~obstacles)
		self.starts = np.array([self.node[s[0], s[1]] for s, _ in agents])
		self.goals = np.array([self.node[g[0], g[1]] for _, g in agents])
		self._paths = {}

	@classmethod
	def load(cls, map_file, scen_file, n):
		return cls(load_map(map_file), load_scenario(scen_file)[:n])

	def path(self, agent):
		'''Its shortest path, as the selector computes it.'''
		if agent not in self._paths:
			path = shortest_path(self.adjacency, self.starts[agent], self.goals[agent])
			if path[-1] != self.goals[agent]:
				raise Unsolved('no solution')
			self._paths[agent] = path
		return self._paths[agent]

	def subinstance(self, agents, blocked=()):
		'''Some agents (numbered 0, 1, ...) with more obstacle cells.'''
		obstacles = self.obstacles.copy()
		obstacles[tuple(self.coords[np.asarray(blocked, dtype=np.int64)].T)] = True
		return Instance(obstacles, [self.agents[a] for a in agents])

	def cells_of(self, other, plan):
		'''A plan of `other` (same grid, other obstacles) in this instance's cell numbers.'''
		rows, cols = other.coords[plan].T
		return self.node[rows, cols]

def conflicts(plans, group):
	'''(times, a, b) of the vertex and swap conflicts between agents of different groups, earliest first.'''
	pos = np.stack([np.pad(p, (0, max(map(len, plans)) - len(p)), mode='edge') for p in plans])
	n, T = pos.shape
	time_, owner = np.indices((n, T))[::-1]
	found = [_duplicates(np.stack([time_.ravel(), pos.ravel()]), owner.ravel())]
	moving = pos[:, :-1] != pos[:, 1:]
	if moving.any():
		u, v = pos[:, :-1][moving], pos[:, 1:][moving]
		found.append(_duplicates(np.stack([time_[:, :-1][moving], np.minimum(u, v), np.maximum(u, v)]), owner[:, :-1][moving], u < v))
	t, a, b = (np.concatenate(x) for x in zip(*found))
	keep = group[a] != group[b]
	order = np.argsort(t[keep], kind='stable')
	return t[keep][order], a[keep][order], b[keep][order]

def _duplicates(keys, owner, direction=None):
	'''(key[0], owner, owner) of equal key columns (vertex: time, cell; swap: time, edge, in opposite directions).'''
	if direction is not None:
		keys = np.vstack([keys, direction])
	order = np.lexsort(keys[::-1])
	sorted_keys = keys[:, order]
	equal = sorted_keys[:, 1:] == sorted_keys[:, :-1]
	same = np.flatnonzero(equal[:-1].all(0) & ~equal[-1] if direction is not None else equal.all(0))
	return sorted_keys[0, same + 1], owner[order[same]], owner[order[same + 1]]

def validate(instance, plans):
	'''(sum of costs, makespan) of a valid solution, else Unsolved('invalid').'''
	for a, plan in enumerate(plans):
		steps = np.abs(np.diff(instance.coords[plan], axis=0)).sum(1)
		if plan[0] != instance.starts[a] or plan[-1] != instance.goals[a] or (steps > 1).any():
			raise Unsolved('invalid')
	if len(conflicts(plans, np.arange(len(plans)))[0]):
		raise Unsolved('invalid')
	arrivals = [int(np.flatnonzero(p != p[-1])[-1]) + 1 if (p != p[-1]).any() else 0 for p in plans]
	return sum(arrivals), max(arrivals)

class Context:
	'''Solves groups of agents in parallel, picks their solvers (policy: a Selector or a solver name), keeps the limit.'''
	def __init__(self, policy, timeout, workers, seed, workdir, solve):
		self.policy, self.workers, self.workdir, self.run_solver = policy, workers, workdir, solve
		self.start = time.perf_counter()
		self.deadline = self.start + timeout
		self.rng = np.random.default_rng(seed)
		self.stats = {'decompose': 0., 'select': 0., 'solve': 0., 'solves': 0, 'rounds': 0, 'replanned': 0, 'max_group': 1}
		self.picks = {}
		self.lock = threading.Lock()

	def remaining(self):
		left = self.deadline - time.perf_counter()
		if left <= 0:
			raise Unsolved('timeout')
		return left

	def decomposed(self):
		self.stats['decompose'] = time.perf_counter() - self.start

	def solve(self, tasks, shuffled=()):
		'''Plans {agent: cells} of each (instance, group) task, all at once; one agent: its shortest path (shuffled: a random one).'''
		plans = [{} for _ in tasks]
		big = [k for k, (_, group) in enumerate(tasks) if len(group) > 1]
		for k, (instance, group) in enumerate(tasks):
			if len(group) == 1:
				plans[k][group[0]] = sample_paths(instance, group[0], 1, self.rng)[0] if k in shuffled else instance.path(group[0])
		solvers = {}
		for instance in {id(tasks[k][0]): tasks[k][0] for k in big}.values():
			mine = [k for k in big if tasks[k][0] is instance]
			solvers.update(zip(mine, self.pick(instance, [tasks[k][1] for k in mine])))
		if big:
			self.stats['max_group'] = max(self.stats['max_group'], *(len(tasks[k][1]) for k in big))
			pool = concurrent.futures.ThreadPoolExecutor(self.workers)
			try:
				futures = {pool.submit(self.solve_group, *tasks[k], solvers[k],
									   self.rng.permutation(tasks[k][1]) if k in shuffled else tasks[k][1]): k
						   for k in sorted(big, key=lambda k: -len(tasks[k][1]))}
				for future in concurrent.futures.as_completed(futures):
					plans[futures[future]] = future.result()
			finally:
				# a failed group's others still run to the limit; their seconds are not counted
				pool.shutdown(wait=True, cancel_futures=True)
		return plans

	def pick(self, instance, groups):
		if isinstance(self.policy, str):
			picks = [self.policy] * len(groups)
		else:
			start = time.perf_counter()
			picks = self.policy.pick(instance, groups)
			self.stats['select'] += time.perf_counter() - start
		for solver in picks:
			self.picks[solver] = self.picks.get(solver, 0) + 1
		return picks

	def solve_group(self, instance, group, solver, order):
		timeout = self.remaining()
		with tempfile.TemporaryDirectory(dir=self.workdir) as directory:
			start = time.perf_counter()
			try:
				result = self.run_solver(write_problem(instance, order, directory), solver, timeout)
			except subprocess.TimeoutExpired:
				raise Unsolved('timeout')
			except subprocess.CalledProcessError as error:
				raise Unsolved('killed' if error.returncode < 0 else 'crashed')
			finally:
				with self.lock:
					self.stats['solve'] += time.perf_counter() - start
					self.stats['solves'] += 1
		if result is None:
			raise Unsolved('timeout' if time.perf_counter() - start >= 0.95 * timeout else 'no solution')
		return {order[int(name[len('agent'):])]: cells(instance, waypoints) for name, waypoints in result['schedule'].items()}

def write_problem(instance, agents, directory):
	'''A MovingAI map and scenario of some agents (x: column, y: row) in a fresh directory; returns the scenario file.'''
	height, width = instance.obstacles.shape
	with open(os.path.join(directory, 'sub.map'), 'w') as f:
		f.write('type octile\nheight {}\nwidth {}\nmap\n'.format(height, width))
		f.write('\n'.join(map(''.join, np.where(instance.obstacles, '@', '.'))) + '\n')
	scen_file = os.path.join(directory, os.path.basename(directory) + '.scen')
	with open(scen_file, 'w') as f:
		f.write('version 1\n')
		for a in agents:
			(sr, sc), (gr, gc) = instance.agents[a]
			f.write('0\tsub.map\t{}\t{}\t{}\t{}\t{}\t{}\t0\n'.format(width, height, sc, sr, gc, gr))
	return scen_file

def cells(instance, waypoints):
	'''A solver's waypoints ({x, y, t}, waits may be left out) as a cell per timestep.'''
	waypoints = sorted(waypoints, key=lambda w: w['t'])
	times = [w['t'] for w in waypoints]
	nodes = instance.node[[w['y'] for w in waypoints], [w['x'] for w in waypoints]]
	return np.repeat(nodes, np.diff(times + [times[-1] + 1]))

# Naive collision probabilities: an agent's shortest paths (its multi-valued decision diagram) with the chance that a
# uniformly random one is at a cell or makes a move at each time.

def mdd(instance, agent):
	'''(cells, times, P(cell at time)), (moves from, to, times, P(move)) of an agent's uniformly random shortest path.'''
	start, goal = instance.starts[agent], instance.goals[agent]
	d = distances(instance.adjacency, unweighted=True, indices=[start, goal])
	cost = d[0, goal]
	if not np.isfinite(cost):
		raise Unsolved('no solution')
	on = np.flatnonzero(d[0] + d[1] == cost)
	on = on[np.argsort(d[0, on], kind='stable')]
	layer = d[0, on]
	step = instance.adjacency[on][:, on].tocoo()
	move = layer[step.col] == layer[step.row] + 1
	step = csr_matrix((np.ones(move.sum()), (step.row[move], step.col[move])), shape=(len(on), len(on)))
	# paths from the start (first cell) to each cell (f) and from each cell to the goal (last; b), in topological order
	unit = identity(len(on), format='csc')
	last = len(on) - 1
	f = np.atleast_1d(spsolve((unit - step.T).tocsc(), _unit(len(on), 0), permc_spec='NATURAL'))
	b = np.atleast_1d(spsolve((unit - step).tocsc(), _unit(len(on), last), permc_spec='NATURAL'))
	rows, cols = step.nonzero()
	return ((on, layer.astype(np.int64), f * b / f[last]),
			(on[rows], on[cols], layer[rows].astype(np.int64), f[rows] * b[cols] / f[last]))

def diagrams(instance, workers):
	'''Every agent's mdd, computed by `workers` processes.'''
	parts = np.array_split(np.arange(len(instance.agents)), workers)
	with concurrent.futures.ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('fork')) as pool:
		return [d for part in pool.map(_diagrams, [instance] * len(parts), parts) for d in part]

def _diagrams(instance, agents):
	return [mdd(instance, a) for a in agents]

def _unit(n, i):
	e = np.zeros(n)
	e[i] = 1
	return e

def sample_paths(instance, agent, count, rng, diagram=None):
	'''`count` uniformly random shortest paths of an agent (cells per timestep), from its MDD.'''
	(on, times, p), (src, dst, _, p_move) = diagram or mdd(instance, agent)
	paths = np.full((count, int(times[-1]) + 1), instance.starts[agent])
	if not len(src):
		return list(paths)
	# P(next = dst | at src) = P(move) / P(src); successors grouped by their source cell
	prob = np.zeros(instance.cells)
	prob[on] = p
	order = np.argsort(src, kind='stable')
	src, dst, chance = src[order], dst[order], p_move[order] / prob[src[order]]
	first, last = np.searchsorted(src, np.arange(instance.cells)), np.searchsorted(src, np.arange(instance.cells), side='right') - 1
	cumulative = np.cumsum(chance)
	for t in range(1, paths.shape[1]):
		here = paths[:, t - 1]
		base = cumulative[first[here]] - chance[first[here]]
		paths[:, t] = dst[np.minimum(np.searchsorted(cumulative, base + rng.random(count), side='right'), last[here])]
	return list(paths)

def collision_graph(instance, diagrams=None):
	'''Sparse symmetric E: expected vertex plus swap conflicts of two agents' independent uniformly random shortest
	paths (agents stay at their goals); the naive collision probability is 1 - exp(-E).'''
	n, cells = len(instance.agents), instance.cells
	diagrams = diagrams or [mdd(instance, a) for a in range(n)]
	horizon = max(int(d[0][1][-1]) for d in diagrams) + 1
	src, dst = instance.graph['edges']
	edge_keys = src.astype(np.int64) * cells + dst
	edge_order = np.argsort(edge_keys)
	edge_id = lambda u, v: edge_order[np.searchsorted(edge_keys[edge_order], u.astype(np.int64) * cells + v)]
	at, moves, back = ([], [], []), ([], [], []), ([], [], [])
	for a, ((on, times, p), (u, v, move_times, p_move)) in enumerate(diagrams):
		wait = np.arange(times[-1] + 1, horizon)
		for (rows, cols, vals), col, val in (
				(at, np.concatenate([times * cells + on, wait * cells + instance.goals[a]]), np.concatenate([p, np.ones(len(wait))])),
				(moves, move_times * len(src) + edge_id(u, v), p_move),
				(back, move_times * len(src) + edge_id(v, u), p_move)):
			rows.append(np.full(len(col), a))
			cols.append(col)
			vals.append(val)
	matrix = lambda parts, width: coo_matrix((np.concatenate(parts[2]), (np.concatenate(parts[0]), np.concatenate(parts[1]))),
											 shape=(n, width)).tocsr()
	vertex = matrix(at, horizon * cells)
	expected = (vertex @ vertex.T + matrix(moves, horizon * len(src)) @ matrix(back, horizon * len(src)).T).tolil()
	expected.setdiag(0)
	return expected.tocsr()

# Initial groups

def overlap_groups(instance, timed):
	'''Connected components of agents whose shortest paths share a cell (timed: a vertex or swap conflict).'''
	n = len(instance.agents)
	paths = [instance.path(a) for a in range(n)]
	if timed:
		_, a, b = conflicts(paths, np.arange(n))
		linked = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
	else:
		visits = coo_matrix((np.ones(sum(map(len, paths))), (np.repeat(np.arange(n), list(map(len, paths))), np.concatenate(paths))),
							shape=(n, instance.cells)).tocsr()
		linked = visits @ visits.T
	return _components(linked)

def _components(graph, members=None):
	_, label = connected_components(graph, directed=False)
	members = np.arange(graph.shape[0]) if members is None else np.asarray(members)
	return [list(members[label == k]) for k in np.unique(label)]

def probabilistic_groups(expected, partition, epsilon, budget, rng):
	'''Groups of the collision graph without edges of probability < epsilon: its connected components, Louvain's
	communities, or components split by minimum cuts (stoer_wagner, karger) of at most `budget` expected conflicts in all.'''
	graph = expected.multiply(expected >= -math.log(1 - epsilon)).tocsr()
	if partition == 'louvain':
		communities = nx.community.louvain_communities(nx.from_scipy_sparse_array(graph), weight='weight', seed=int(rng.integers(2 ** 31)))
		return [sorted(c) for c in communities]
	groups = _components(graph)
	if partition == 'components':
		return groups
	spent, done = 0., []
	while groups:
		groups.sort(key=len)
		group = groups.pop()
		if len(group) == 1:
			done.append(group)
			continue
		cut, side = min_cut(graph[group][:, group], partition, rng)
		if spent + cut > budget:
			done.append(group)
			continue
		spent += cut
		for part in (side, ~side):
			members = np.asarray(group)[part]
			groups += _components(graph[members][:, members], members)
	return done

def min_cut(graph, method, rng, trials=20):
	'''(weight, boolean side) of a minimum cut of a connected weighted graph: Stoer-Wagner, or the best of `trials`
	runs of Karger's contraction (a minimum spanning tree under random keys, its heaviest edge removed).'''
	if method == 'stoer_wagner':
		weight, (side, _) = nx.stoer_wagner(nx.from_scipy_sparse_array(graph))
		mask = np.zeros(graph.shape[0], dtype=bool)
		mask[list(side)] = True
		return weight, mask
	edges = triu(graph, 1).tocoo()
	best = (math.inf, None)
	for _ in range(trials):
		# edge e is contracted before f with probability w_e / (w_e + w_f), as in weighted Karger
		keys = rng.exponential(size=len(edges.data)) / edges.data
		tree = minimum_spanning_tree(coo_matrix((keys, (edges.row, edges.col)), shape=graph.shape)).tocoo()
		heaviest = np.argmax(tree.data)
		keep = np.arange(len(tree.data)) != heaviest
		_, label = connected_components(coo_matrix((tree.data[keep], (tree.row[keep], tree.col[keep])), shape=graph.shape), directed=False)
		side = label == label[0]
		weight = graph[side][:, ~side].sum()
		if weight < best[0]:
			best = (weight, side)
	return best

# Methods

def detect(context, instance, groups, parallel, restart=False):
	"""Solve the groups, then merge conflicting groups and solve them again until no two groups conflict: the groups of
	the earliest conflict (Standley), or (parallel) of every conflict whose groups are not merged yet this round, earliest
	first, solved at once. restart: a pair's first conflict re-samples the smaller group's solution instead (agents in
	random order; one agent: a random shortest path)."""
	n = len(instance.agents)
	context.stats['groups'] = len(groups)
	group = np.empty(n, dtype=np.int64)
	members = dict(enumerate(groups))
	for k, g in members.items():
		group[g] = k
	plans = [None] * n
	for solved in context.solve([(instance, g) for g in members.values()]):
		for a, plan in solved.items():
			plans[a] = plan
	tried = set()
	while True:
		_, a, b = conflicts(plans, group)
		if not len(a):
			return plans
		context.stats['rounds'] += 1
		merges, resample, busy = [], [], set()
		for pair in zip(group[a], group[b]):
			if busy & set(pair):
				continue
			busy.update(pair)
			key = frozenset(frozenset(members[k]) for k in pair)
			if restart and key not in tried:
				tried.add(key)
				resample.append(min(pair, key=lambda k: len(members[k])))
			else:
				merges.append(pair)
			if not parallel:
				break
		changed = []
		for x, y in merges:
			new = max(members) + 1
			members[new] = sorted(members.pop(x) + members.pop(y))
			group[members[new]] = new
			changed.append(new)
		context.stats['replanned'] += sum(len(members[k]) for k in changed + resample)
		tasks = [(instance, members[k]) for k in changed + resample]
		for solved in context.solve(tasks, shuffled=set(range(len(changed), len(tasks)))):
			for agent, plan in solved.items():
				plans[agent] = plan

def standley(context, instance):
	context.decomposed()
	return detect(context, instance, [[a] for a in range(len(instance.agents))], parallel=False)

def pid(context, instance, initial='npc', partition='louvain', epsilon=0.01, budget=1., resolution='merge'):
	if initial == 'all':
		groups = [list(range(len(instance.agents)))]
	elif initial == 'npc':
		expected = collision_graph(instance, diagrams(instance, context.workers))
		groups = probabilistic_groups(expected, partition, epsilon, budget, context.rng)
	else:
		groups = overlap_groups(instance, timed=initial == 'time')
	context.decomposed()
	return detect(context, instance, groups, parallel=True, restart=resolution == 'restart')

def layered_order(instance):
	'''LayeredMAPF's sub-instances (agent lists) in the order they are solved.'''
	n, cells = len(instance.agents), instance.cells
	marked = np.zeros(cells, dtype=bool)
	marked[instance.starts] = marked[instance.goals] = True
	src, dst = instance.graph['edges']
	# fewest marked cells first, then the shortest
	weights = csr_matrix((1. + (cells + 1) * marked[dst], (src, dst)), shape=(cells, cells))
	start_of = dict(zip(instance.starts.tolist(), range(n)))
	goal_of = dict(zip(instance.goals.tolist(), range(n)))
	before, after = [], []
	for chunk in range(0, n, 64):
		agents = range(chunk, min(n, chunk + 64))
		_, parent = dijkstra(weights, indices=instance.starts[list(agents)], return_predecessors=True)
		for row, a in enumerate(agents):
			cell = instance.goals[a]
			while cell != instance.starts[a]:
				if cell < 0:
					raise Unsolved('no solution')
				for other, first in ((start_of.get(cell), True), (goal_of.get(cell), False)):
					if other is not None and other != a:
						before.append(other if first else a)
						after.append(a if first else other)
				cell = parent[row, cell]
	order = coo_matrix((np.ones(len(before)), (before, after)), shape=(n, n)).tocsr()
	count, label = connected_components(order, directed=True, connection='strong')
	dag = coo_matrix((np.ones(len(before)), (label[before], label[after])), shape=(count, count)).tocsr()
	dag.setdiag(0)
	dag.eliminate_zeros()
	# level: the longest chain of components before it
	level = np.zeros(count, dtype=np.int64)
	indegree = np.diff(dag.tocsc().indptr)
	ready = list(np.flatnonzero(indegree == 0))
	while ready:
		k = ready.pop()
		for j in dag.indices[dag.indptr[k]:dag.indptr[k + 1]]:
			level[j] = max(level[j], level[k] + 1)
			indegree[j] -= 1
			if indegree[j] == 0:
				ready.append(j)
	return [list(np.flatnonzero(label == k)) for k in sorted(range(count), key=lambda k: (level[k], k))]

def layered(context, instance, parallel=False):
	"""Sub-instances one after another (parallel: solved at once; they do not depend on each other's plans), each
	started as early as it conflicts with no earlier one (LayeredMAPF's compression)."""
	order = layered_order(instance)
	context.stats['groups'] = len(order)
	context.decomposed()
	subs = []
	for k, agents in enumerate(order):
		blocked = [instance.goals[a] for earlier in order[:k] for a in earlier] + \
				  [instance.starts[a] for later in order[k + 1:] for a in later]
		subs.append(instance.subinstance(agents, blocked))
	solved = context.solve([(sub, list(range(len(sub.agents)))) for sub in subs]) if parallel else \
		[context.solve([(sub, list(range(len(sub.agents))))])[0] for sub in subs]
	plans, placed = [None] * len(instance.agents), Placed(instance.cells)
	for agents, sub, sub_plans in zip(order, subs, solved):
		mine = [instance.cells_of(sub, sub_plans[i]) for i in range(len(agents))]
		offset = placed.earliest(mine)
		for a, plan in zip(agents, mine):
			plans[a] = np.concatenate([np.full(offset, plan[0]), plan])
			placed.add(plans[a])
	return plans

class Placed:
	"""Plans placed so far, as visits (cell, time) and moves (from, to, time)."""
	def __init__(self, cells):
		self.cells = cells
		self.visits, self.moves = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int64)]

	def add(self, plan):
		t = np.arange(len(plan))
		self.visits.append(plan * BIG_TIME + t)
		self.moves.append((plan[1:] * self.cells + plan[:-1]) * BIG_TIME + t[:-1])

	def earliest(self, plans):
		"""Smallest delay of plans (whose starts no placed plan visits, and whose cells exclude placed goals) that
		conflicts with no placed plan: no shared (cell, time), no swap, nobody at a goal after its agent arrives."""
		visits, moves = (np.sort(np.concatenate(x)) for x in (self.visits, self.moves))
		forbidden, lower = [], 0
		for plan in plans:
			t = np.arange(len(plan))
			forbidden.append(_later(visits, plan * BIG_TIME, t))
			forward = (plan[:-1] * self.cells + plan[1:]) * BIG_TIME
			forbidden.append(_later(moves, forward, t[:-1]))
			at_goal = visits[np.searchsorted(visits, plan[-1] * BIG_TIME):np.searchsorted(visits, (plan[-1] + 1) * BIG_TIME)]
			if len(at_goal):
				lower = max(lower, int(at_goal.max() % BIG_TIME) - (len(plan) - 1) + 1)
		forbidden = np.unique(np.concatenate(forbidden))
		forbidden = forbidden[forbidden >= lower]
		gaps = np.flatnonzero(forbidden != lower + np.arange(len(forbidden)))
		return lower + (gaps[0] if len(gaps) else len(forbidden))

BIG_TIME = 1 << 20

def _later(keys, prefixes, times):
	"""Delays d with key prefix + times + d in the sorted keys (keys: prefix + time; prefix a multiple of BIG_TIME)."""
	lo, hi = np.searchsorted(keys, prefixes), np.searchsorted(keys, prefixes + BIG_TIME)
	counts = hi - lo
	if not counts.sum():
		return np.zeros(0, dtype=np.int64)
	index = np.repeat(lo - np.concatenate([[0], np.cumsum(counts)[:-1]]), counts) + np.arange(counts.sum())
	return keys[index] % BIG_TIME - np.repeat(times, counts)

def routing(context, instance):
	'''Each agent to a distinct random free cell of its start's component, then to its goal; both solved at once.'''
	n = len(instance.agents)
	_, component = connected_components(instance.adjacency, directed=False)
	free = {}
	for cell in context.rng.permutation(instance.cells):
		free.setdefault(component[cell], []).append(cell)
	via = np.array([free[component[s]].pop() for s in instance.starts])
	middle = [tuple(c) for c in instance.coords[via].tolist()]
	legs = [Instance(instance.obstacles, [(s, m) for (s, _), m in zip(instance.agents, middle)]),
			Instance(instance.obstacles, [(m, g) for m, (_, g) in zip(middle, instance.agents)])]
	context.stats['groups'] = 2
	context.decomposed()
	first, second = context.solve([(leg, list(range(n))) for leg in legs])
	wait = max(len(p) for p in first.values())
	return [np.concatenate([np.pad(first[a], (0, wait - len(first[a])), mode='edge'), second[a][1:]]) for a in range(n)]

METHODS = {
	'standley': (standley, {}),
	'layered': (layered, {}),
	'routing': (routing, {}),
	'pid': (pid, {}),
	# ablations
	'pid_stoer_wagner': (pid, {'partition': 'stoer_wagner'}),
	'pid_karger': (pid, {'partition': 'karger'}),
	'pid_components': (pid, {'partition': 'components'}),
	'pid_restart': (pid, {'resolution': 'restart'}),
	'naive_space': (pid, {'initial': 'space'}),
	'naive_time': (pid, {'initial': 'time'}),
	'layered_parallel': (layered, {'parallel': True}),
	# no decomposition: the whole instance by the policy's solver
	'single': (pid, {'initial': 'all'}),
}

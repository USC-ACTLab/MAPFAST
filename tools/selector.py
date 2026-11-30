'''
MAPFAST-GNN as a selector for arbitrary sets of agents: a fold network saved by `train_gnn.py --save-networks`,
at a chosen epoch, picks a solver for each group of agents of an instance in one batched forward pass.
'''
import os
import sys

import torch

from build_graphs import GLOBAL_FEATURES, NODE_FEATURES, scenario_graph

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models'))
from gnn import SolverGNN, collate

class Selector:
	def __init__(self, weights, epoch):
		saved = torch.load(weights)
		self.config, self.solvers = saved['config'], saved['solvers']
		assert self.config['loss'] != 'censored', 'censored networks need decision_scores'
		self.global_stats = [s.numpy() for s in saved['global_stats']]
		self.net = SolverGNN(len(NODE_FEATURES), len(GLOBAL_FEATURES), len(self.solvers), self.config['kind'],
							 self.config['hidden'], self.config['layers'])
		self.net.load_state_dict(saved['states'][epoch])
		self.net.eval()

	def pick(self, instance, groups):
		'''Solver name per group (lists of agent indices) of a decompose.Instance.'''
		scenarios, graphs = {}, {}
		for k, group in enumerate(groups):
			paths = [instance.path(a) for a in group]
			scenarios[k], graph = scenario_graph(instance.obstacles.shape, instance.node, instance.cells,
												 [instance.agents[a] for a in group], paths, 'map', k, {k: len(group)})
			graphs.update(graph)
		batch = {'maps': {'map': instance.graph}, 'scenarios': scenarios, 'instances': graphs}
		reach = self.config['layers'] + 1 if self.config['kind'] == 'sage' else None
		inputs = collate(list(range(len(groups))), batch, 'cpu', self.global_stats, self.config['edges'] == 'paths', reach)
		with torch.inference_mode():
			outputs = self.net(*inputs, len(groups))
		return [self.solvers[i] for i in outputs.argmax(1).tolist()]

'''
MAPFAST-GNN as a selector for arbitrary sets of agents: fold networks saved by `train_gnn.py --save-networks` (one, or
several with their outputs averaged), at a chosen epoch, pick a solver for each group of agents of an instance in one
batched forward pass.
'''
import os
import sys

import torch

from build_graphs import GLOBAL_FEATURES, NODE_FEATURES, scenario_graph

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models'))
from gnn import SolverGNN, collate

class Selector:
	def __init__(self, weights, epoch):
		'''weights: a saved fold network's file or a list of them; each network keeps its own feature statistics.'''
		self.nets = []
		for path in [weights] if isinstance(weights, str) else weights:
			saved = torch.load(path)
			self.config, self.solvers = saved['config'], saved['solvers']
			assert self.config['loss'] != 'censored', 'censored networks need decision_scores'
			net = SolverGNN(len(NODE_FEATURES), len(GLOBAL_FEATURES), len(self.solvers), self.config['kind'],
							self.config['hidden'], self.config['layers'])
			net.load_state_dict(saved['states'][epoch])
			self.nets.append((net.eval(), [s.numpy() for s in saved['global_stats']]))

	def pick(self, instance, groups):
		'''Solver name per group (lists of agent indices) of a decompose.Instance.'''
		return [self.solvers[i] for i in self.outputs(instance, groups).argmax(1).tolist()]

	def predict(self, instance, groups):
		'''Predicted seconds of each group's pick (runtime loss: outputs are -log(1 + seconds)).'''
		assert self.config['loss'] == 'runtime', 'only runtime networks predict seconds'
		return (torch.expm1(-self.outputs(instance, groups).max(1).values)).clamp(min=0).tolist()

	def outputs(self, instance, groups):
		scenarios, graphs = {}, {}
		for k, group in enumerate(groups):
			paths = [instance.path(a) for a in group]
			scenarios[k], graph = scenario_graph(instance.obstacles.shape, instance.node, instance.cells,
												 [instance.agents[a] for a in group], paths, 'map', k, {k: len(group)})
			graphs.update(graph)
		batch = {'maps': {'map': instance.graph}, 'scenarios': scenarios, 'instances': graphs}
		reach = self.config['layers'] + 1 if self.config['kind'] == 'sage' else None
		with torch.inference_mode():
			return torch.stack([net(*collate(list(range(len(groups))), batch, 'cpu', stats, self.config['edges'] == 'paths', reach),
									len(groups)) for net, stats in self.nets]).mean(0)

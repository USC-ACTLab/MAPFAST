'''
MAPFAST-GNN: cell nodes (4-connected) plus agent nodes linked to their start, goal and (paths=True) path cells,
with per-relation weights. Plain PyTorch; a batch is the disjoint union of its graphs. TokenTransformer: the same
information as agent and map-patch tokens, without message passing (an ablation).
'''
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KINDS = ('sage', 'gin', 'transformer')
# kinds whose cells beyond collate's reach all share one embedding (neighbours averaged, not summed)
LOCAL = ('sage', 'transformer')
# map patches per side of TokenTransformer's grid
PATCHES = 32
TOKEN_FEATURES = ('agent', 'free', 'starts', 'goals', 'paths', 'length', 'detour', 'overlap', 'row', 'column', 'goal_row', 'goal_column')
RELATIONS = ('cell-cell', 'start-agent', 'agent-start', 'goal-agent', 'agent-goal', 'path-agent', 'agent-path')

class GraphLayer(nn.Module):
	'''
	Relational (Schlichtkrull et al., 2018) GraphSAGE (Hamilton et al., 2017), GIN (Xu et al., 2019) or graph
	transformer (Shi et al., 2021, relations as edge features) layer: sage: W h_i + sum_r W_r mean_{N_r(i)} h_j;
	gin: MLP((1 + eps) h_i + sum_r W_r sum_{N_r(i)} h_j); transformer: W h_i + sum_{N(i)} softmax_j(q_i . k_j) v_j per head
	'''
	def __init__(self, kind, dim, heads=4):
		super().__init__()
		if kind not in KINDS:
			raise ValueError('unknown layer {} (one of {})'.format(kind, ', '.join(KINDS)))
		self.kind = kind
		if kind == 'transformer':
			self.heads = heads
			self.query, self.key, self.value, self.self_linear = (nn.Linear(dim, dim) for _ in range(4))
			self.relation = nn.Embedding(len(RELATIONS), dim)
			return
		# all W_r as one matrix, W_r its column block r
		self.neighbour_linear = nn.Linear(len(RELATIONS) * dim, dim, bias=False)
		if kind == 'sage':
			self.self_linear = nn.Linear(dim, dim)
		else:
			self.eps = nn.Parameter(torch.zeros(1))
			self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))

	def forward(self, h, *graph):
		'''graph: relations()'s, or (edge_index, edge_type) for the transformer.'''
		return self.attend(h, *graph) if self.kind == 'transformer' else self.aggregate(h, *graph)

	def attend(self, h, edge_index, edge_type):
		source, target = edge_index
		nodes, dim = h.shape
		relation = self.relation(edge_type)
		split = lambda x: x.view(len(x), self.heads, -1)
		query, key, value = split(self.query(h)[target]), split(self.key(h)[source] + relation), split(self.value(h)[source] + relation)
		score = (query * key).sum(-1) / math.sqrt(dim // self.heads)
		index = target.unsqueeze(1).expand_as(score)
		top = torch.zeros(nodes, self.heads, device=h.device).scatter_reduce(0, index, score, 'amax', include_self=False)
		weight = (score - top[target]).exp()
		weight = weight / torch.zeros(nodes, self.heads, device=h.device).index_add_(0, target, weight)[target]
		return self.self_linear(h).index_add_(0, target, (weight.unsqueeze(-1) * value).view(-1, dim))

	def aggregate(self, h, adjacency, target, bounds):
		'''adjacency: (relation, target) rows x nodes, row r of relation k in bounds[k]:bounds[k + 1], node target[r].'''
		dim = h.shape[1]
		aggregates = torch.sparse.mm(adjacency, h)
		out = self.self_linear(h) if self.kind == 'sage' else (1 + self.eps) * h
		# W_k only on the rows that have relation k: a fraction of the nodes for every relation but cell-cell
		for k, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
			if hi > lo:
				out.index_add_(0, target[lo:hi], aggregates[lo:hi] @ self.neighbour_linear.weight[:, k * dim:(k + 1) * dim].T)
		return out if self.kind == 'sage' else self.mlp(out)

	def far(self, h):
		'''The layer on a cell whose neighbours all have its embedding h and that has no agents.'''
		if self.kind == 'transformer':
			return self.self_linear(h) + self.value(h) + self.relation.weight[0]
		return self.self_linear(h) + h @ self.neighbour_linear.weight[:, :len(h)].T

def relations(edge_index, edge_type, nodes, mean):
	'''Sparse adjacency from (relation, target) rows to source nodes (weights 1 / degree if mean), row targets, bounds.'''
	present, row, count = torch.unique(edge_type * nodes + edge_index[1], return_inverse=True, return_counts=True)
	weight = 1 / count[row].float() if mean else torch.ones(len(row), device=row.device)
	adjacency = torch.sparse_coo_tensor(torch.stack([row, edge_index[0]]), weight, (len(present), nodes)).coalesce()
	bounds = torch.searchsorted(present, torch.arange(len(RELATIONS) + 1, device=present.device) * nodes).tolist()
	return adjacency, present % nodes, bounds

class SolverGNN(nn.Module):
	'''Residual message passing -> mean/max pool of cells and of agents + global features -> MLP, one output per solver.'''
	def __init__(self, node_dim, global_dim, solvers, kind='sage', hidden=128, layers=4, dropout=0.1):
		super().__init__()
		self.encode = nn.Linear(node_dim, hidden)
		self.layers = nn.ModuleList(GraphLayer(kind, hidden) for _ in range(layers))
		self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
		self.dropout = nn.Dropout(dropout)
		self.head = nn.Sequential(
			nn.Linear(4 * hidden + global_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, solvers))

	def forward(self, x, edge_index, edge_type, batch, kind, glob, far, graphs):
		layer_kind = self.layers[0].kind
		graph = (edge_index, edge_type) if layer_kind == 'transformer' else relations(edge_index, edge_type, len(x), layer_kind == 'sage')
		h = F.relu(self.encode(x))
		for layer, norm in zip(self.layers, self.norms):
			h = h + self.dropout(F.relu(norm(layer(h, *graph))))

		# group 2g: graph g's cells, 2g + 1: its agents
		group = 2 * batch + kind
		counts = torch.zeros(2 * graphs, device=x.device).index_add_(0, group, torch.ones(len(group), device=x.device))
		sums = torch.zeros(2 * graphs, h.shape[1], device=x.device).index_add_(0, group, h)
		index = group.unsqueeze(1).expand_as(h)
		maximum = torch.full((2 * graphs, h.shape[1]), float('-inf'), device=x.device).scatter_reduce(0, index, h, 'amax')
		if far.any():
			# collate's left-out cells all have one embedding: a cell without agents among such cells, layer by layer
			cell = F.relu(self.encode.bias)
			for layer, norm in zip(self.layers, self.norms):
				cell = cell + F.relu(norm(layer.far(cell)))
			far = F.pad(far.unsqueeze(1), (0, 1)).view(-1, 1)
			counts = counts + far.squeeze(1)
			sums = sums + far * cell
			maximum = torch.where(far > 0, torch.maximum(maximum, cell), maximum)
		mean = sums / counts.clamp(min=1).unsqueeze(1)
		maximum = maximum.masked_fill(counts.unsqueeze(1) == 0, 0)
		return self.head(torch.cat([mean.view(graphs, -1), maximum.view(graphs, -1), glob], dim=1))

class TokenTransformer(nn.Module):
	'''Transformer encoder over map-patch and agent tokens (tokens()) -> mean/max pool of each kind + global features -> MLP.'''
	def __init__(self, token_dim, global_dim, solvers, hidden=128, layers=4, dropout=0.1, heads=4):
		super().__init__()
		self.encode = nn.Linear(token_dim, hidden)
		layer = nn.TransformerEncoderLayer(hidden, heads, 4 * hidden, dropout, batch_first=True, norm_first=True)
		self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
		self.head = nn.Sequential(
			nn.Linear(4 * hidden + global_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, solvers))

	def forward(self, tokens, padding, agent, glob, graphs):
		h = self.encoder(F.relu(self.encode(tokens)), src_key_padding_mask=padding)
		means, maxima = [], []
		for mask in (~padding & ~agent, ~padding & agent):
			mask = mask.unsqueeze(-1)
			count = mask.sum(1)
			means.append((h * mask).sum(1) / count.clamp(min=1))
			maxima.append(h.masked_fill(~mask, float('-inf')).amax(1).masked_fill(count == 0, 0))
		return self.head(torch.cat(means + maxima + [glob], dim=1))

def network(config, node_dim, global_dim, outputs, dropout=0.1):
	if config['kind'] == 'tokens':
		return TokenTransformer(len(TOKEN_FEATURES), global_dim, outputs, config['hidden'], config['layers'], dropout)
	return SolverGNN(node_dim, global_dim, outputs, config['kind'], config['hidden'], config['layers'], dropout)

def inputs(names, graphs, device, global_stats, config):
	'''The network's input tensors for a batch of instances (without the batch size).'''
	if config['kind'] == 'tokens':
		return tokens(names, graphs, device, global_stats)
	reach = config['layers'] + 1 if config['kind'] in LOCAL else None
	return collate(names, graphs, device, global_stats, config['edges'] == 'paths', reach)

def graph_size(name, graphs, kind=None):
	'''Nodes (tokens for kind tokens: at most PATCHES^2 patches) of an instance.'''
	g = graphs['instances'][name]
	cells = graphs['maps'][graphs['scenarios'][g['scenario']]['map']]['cells']
	return (min(cells, PATCHES ** 2) if kind == 'tokens' else cells) + g['agents']

def agent_paths(s, n, cells):
	'''(path cells, visits per cell, cells per path, other agents' visits to each path) of a scenario's first n agents.'''
	path_cells = s['paths'][:s['offsets'][n]]
	visits = np.bincount(path_cells, minlength=cells)
	on_path = np.concatenate([[0], np.cumsum(visits[path_cells])])
	cells_on_path = np.diff(s['offsets'][:n + 1])
	return path_cells, visits, cells_on_path, on_path[s['offsets'][1:n + 1]] - on_path[s['offsets'][:n]] - cells_on_path

def tokens(names, graphs, device, global_stats=None):
	'''
	TokenTransformer's batch: per instance, one token per map patch (the map split into at most PATCHES x PATCHES
	squares; free fraction, log starts, goals and path visits per free cell) and per agent (gnn's agent features), each
	with its position (patch centre, or start and goal) over the map's longer side. Returns (tokens, padding, agent, glob).
	'''
	batch = []
	for name in names:
		g = graphs['instances'][name]
		s = graphs['scenarios'][g['scenario']]
		m = graphs['maps'][s['map']]
		n, cells = g['agents'], m['cells']
		_, visits, cells_on_path, overlap = agent_paths(s, n, cells)
		side = max(m['shape'])
		size = math.ceil(side / PATCHES)
		coords = m['coords'].astype(np.int64)
		patch = (coords[:, 0] // size) * PATCHES + coords[:, 1] // size
		present, patch = np.unique(patch, return_inverse=True)
		count = lambda weights: np.bincount(patch, weights, minlength=len(present))
		free = count(None)
		centre = (np.stack([present // PATCHES, present % PATCHES], 1) + 0.5) * size / side
		patches = np.column_stack([np.zeros(len(present)), free / size ** 2,
								   np.log1p(count(np.bincount(s['start'][:n], minlength=cells)) / free),
								   np.log1p(count(np.bincount(s['goal'][:n], minlength=cells)) / free),
								   np.log1p(count(visits) / free), np.zeros((len(present), 3)), centre, centre])
		agents = np.column_stack([np.ones(n), np.zeros((n, 4)), np.log1p(np.maximum(cells_on_path - 1, 0)), s['detour'][:n],
								  np.log1p(overlap), coords[s['start'][:n]] / side, coords[s['goal'][:n]] / side])
		batch.append(np.concatenate([patches, agents]).astype(np.float32))

	width = max(len(b) for b in batch)
	x = np.zeros((len(batch), width, len(TOKEN_FEATURES)), dtype=np.float32)
	padding = np.ones((len(batch), width), dtype=bool)
	for i, b in enumerate(batch):
		x[i, :len(b)], padding[i, :len(b)] = b, False
	glob = np.stack([graphs['instances'][n]['glob'] for n in names]).astype(np.float32)
	if global_stats is not None:
		glob = (glob - global_stats[0]) / global_stats[1]
	tensor = lambda a: torch.from_numpy(a).to(device)
	return tensor(x), tensor(padding), tensor(x[:, :, 0] > 0), tensor(glob)

def collate(names, graphs, device, global_stats=None, paths=False, reach=None):
	'''
	Batches instances of a build_graphs.py file, computing node features. global_stats: (mean, std) of the global
	features. reach (sage, layers + 1): leave out the cells further than that from every start, goal and path cell;
	their embeddings are all equal, so SolverGNN adds them back exactly. Returns tensors (x, edge_index, edge_type,
	batch, kind (0 cell, 1 agent), glob, far: cells left out per graph).
	'''
	xs, edges, types, batch, kind, far = [], [], [], [], [], []
	base = 0
	for i, name in enumerate(names):
		g = graphs['instances'][name]
		s = graphs['scenarios'][g['scenario']]
		m = graphs['maps'][s['map']]
		n, cells = g['agents'], m['cells']
		path_cells, visits, cells_on_path, overlap = agent_paths(s, n, cells)

		x = np.zeros((cells + n, 7), dtype=np.float32)
		x[:cells, 1] = np.bincount(s['start'][:n], minlength=cells)
		x[:cells, 2] = np.bincount(s['goal'][:n], minlength=cells)
		x[:cells, 3] = np.log1p(visits)
		x[cells:, 0] = 1
		x[cells:, 4] = np.log1p(np.maximum(cells_on_path - 1, 0))
		x[cells:, 5] = s['detour'][:n]
		x[cells:, 6] = np.log1p(overlap)
		keep = np.ones(cells + n, dtype=bool)
		if reach is not None:
			source, target = m['edges']
			# isolated cells have no neighbours to average, so they are kept
			keep[:cells] = np.bincount(source, minlength=cells) == 0
			keep[path_cells] = keep[s['start'][:n]] = keep[s['goal'][:n]] = True
			for _ in range(reach):
				keep[target[keep[source]]] = True
		node = np.cumsum(keep) - 1
		cell_edges = m['edges'][:, keep[m['edges'][0]] & keep[m['edges'][1]]]
		agents = np.arange(cells, cells + n)
		links = [(s['start'][:n], agents, 1), (s['goal'][:n], agents, 3)]
		if paths:
			links.append((path_cells, np.repeat(agents, cells_on_path), 5))
		edges.append(node[cell_edges] + base)
		types.append(np.zeros(cell_edges.shape[1], dtype=np.int64))
		for cell, agent, relation in links:
			edges += [node[np.stack([cell, agent])] + base, node[np.stack([agent, cell])] + base]
			types += [np.full(len(cell), relation), np.full(len(cell), relation + 1)]
		nodes = int(keep.sum())
		xs.append(x[keep])
		batch.append(np.full(nodes, i))
		kind.append(np.repeat([0, 1], [nodes - n, n]))
		far.append(cells + n - nodes)
		base += nodes

	glob = np.stack([graphs['instances'][n]['glob'] for n in names]).astype(np.float32)
	if global_stats is not None:
		glob = (glob - global_stats[0]) / global_stats[1]
	tensor = lambda a, dtype: torch.from_numpy(np.ascontiguousarray(a)).to(device=device, dtype=dtype)
	return (tensor(np.concatenate(xs), torch.float32), tensor(np.concatenate(edges, axis=1), torch.long),
			tensor(np.concatenate(types), torch.long), tensor(np.concatenate(batch), torch.long), tensor(np.concatenate(kind), torch.long), tensor(glob, torch.float32),
			tensor(np.array(far), torch.float32))

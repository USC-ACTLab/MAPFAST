'''
Tables (LaTeX + markdown) and figures (PNG + PDF) of a tools/decomposition_experiment.py run; <out>/paper/ has the
RAPIDMAPF paper's tables (its exact tabulars) and figures, read from the paper's results/ folder when present:
python tools/decomposition_report.py OUT [--benchmark RESULTS.csv] [--out DIR (default OUT/report)] [--policy selector]
'''
import argparse
import csv
import glob
import os
import re
import shutil
import warnings

import numpy as np
import scipy.stats

from movingai import MAP_FAMILIES, agent_count, map_family
from plots import SERIES_1, SERIES_2, SERIES_3, SERIES_4, SERIES_5, SERIES_6, SERIES_7, SERIES_8, TEXT_2, plt

FAMILY_COLORS = dict(zip(MAP_FAMILIES, (SERIES_1, SERIES_4, SERIES_3, SERIES_2, SERIES_5, SERIES_7, SERIES_8)))
NOT_BEST_KNOWN = ('mapf_prioritized_sipp', 'ecbs')
# the main methods (run on every instance) as (paper label, method, policy); 'selector' is replaced by --policy
PAPER_METHODS = [('Best single solver', 'whole', 'bcp2'), ('Parallel portfolio (10 solvers)', 'whole', 'portfolio'),
				 ('Selector', 'whole', 'selector'), ('No decomposition', 'single', 'selector'),
				 ('Selector + random intermediate routing', 'routing', 'selector'), ('Selector + ID~\\cite{standley2010finding}', 'standley', 'selector'),
				 ('Best single solver + ID', 'standley', 'bcp2'), ('Selector + ID, same-cost replan', 'standley_avoid', 'selector'),
				 ('Selector + LayeredMAPF~\\cite{yao2025layeredmapf}, static', 'layered', 'selector'),
				 ('Selector + LayeredMAPF, dynamic', 'layered_dynamic', 'selector'),
				 ('Selector + PID (ours)', 'pid', 'selector'), ('Selector + PID+ (ours)', 'pid_plus', 'selector')]
MAIN = [(m, p, re.sub(r'~\\cite\{[^}]*\}', '', label)) for label, m, p in PAPER_METHODS]
# the scaling and family figures' methods
FIGURE_METHODS = ('whole', 'standley', 'layered_dynamic', 'routing', 'pid_plus')
ABLATIONS = [('Partitioning', [('pid', 'Louvain (max modularity)'), ('pid_stoer_wagner', 'Stoer-Wagner min cut'),
								('pid_karger', 'Karger min cut'), ('pid_components', 'Connected components'), ('pid_runtime', 'Runtime-aware cuts')]),
			 ('Edge weights', [('pid', '$P_{npc}$'), ('pid_corrected', 'Calibrated $P_{npc}$'), ('naive_time', 'Unweighted (ID-style)'),
							   ('naive_space', 'Space only')]),
			 ('Collision resolution', [('pid', 'Merge'), ('pid_avoid', 'Same-cost replan, then merge'), ('pid_restart', 'Randomized restart')]),
			 ('One-agent paths', [('pid', 'Shortest'), ('pid_paths', 'Conflict-avoiding')]),
			 ('Whole-instance race', [('pid', 'None'), ('pid_race', 'Race')]),
			 ('Layered', [('layered', 'Sequential'), ('layered_parallel', 'Parallel'), ('layered_dynamic', 'Dynamic')])]

def read_csv(path):
	if not os.path.exists(path):
		print('skipping missing', path)
		return None
	with open(path) as f:
		return list(csv.DictReader(f))

def number(row, key):
	return float(row[key]) if row[key] != '' else np.nan

def mean(values):
	values = [v for v in values if not np.isnan(v)]
	return np.mean(values) if values else np.nan

def best_known(path):
	'''{instance: lowest SoC of an optimal solver}.'''
	best = {}
	for row in read_csv(path) or []:
		if row['seconds'] != '' and row['cost'] != '' and row['solver'] not in NOT_BEST_KNOWN:
			best[row['map']] = min(best.get(row['map'], np.inf), float(row['cost']))
	return best

def select(rows, method, policy):
	return {r['instance']: r for r in rows if r['method'] == method and r['policy'] == policy}

def format_cell(value, digits=2):
	return '--' if np.isnan(value) else '{:.{}f}'.format(value, digits)

def write_table(header, rows, base, caption):
	'''Markdown to `base`.md and stdout, LaTeX to `base`.tex; a None row is a rule.'''
	md = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
	tex = ['\\begin{table}[t]', '\\centering', '\\caption{' + caption + '}', '\\begin{tabular}{l' + 'r' * (len(header) - 1) + '}',
		   '\\toprule', ' & '.join(header) + ' \\\\', '\\midrule']
	for row in rows:
		md.append('| ' + ' | '.join(row) + ' |' if row else '')
		tex.append(' & '.join(c.replace('_', '\\_') for c in row) + ' \\\\' if row else '\\midrule')
	tex += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
	md = [line for line in md if line]
	with open(base + '.md', 'w') as f:
		f.write('\n'.join(md) + '\n')
	with open(base + '.tex', 'w') as f:
		f.write('\n'.join(tex) + '\n')
	print('\n' + caption + '\n' + '\n'.join(md))

def methods_table(rows, policy, best, out):
	main = [(m, policy if p == 'selector' else p, label) for m, p, label in MAIN]
	runs = [(label, select(rows, m, p)) for m, p, label in main]
	runs = [(label, run) for label, run in runs if run]
	table = []
	for block in ('test', 'large', 'all'):
		runs_block = [(label, {i: r for i, r in run.items() if block == 'all' or r['set'] == block}) for label, run in runs]
		if not any(run for _, run in runs_block):
			continue
		common = set.intersection(*(set(i for i, r in run.items() if r['solved'] == '1') for _, run in runs_block))
		min_makespan = {i: np.nanmin([number(run[i], 'makespan') for _, run in runs_block]) for i in common}
		table.append(None)
		for label, run in runs_block:
			solved = [r for r in run.values() if r['solved'] == '1']
			soc = mean([number(run[i], 'soc') / best[i] for i in common if i in best])
			makespan = mean([number(run[i], 'makespan') / min_makespan[i] for i in common])
			table.append([block, label, format_cell(len(solved) / max(len(run), 1)), format_cell(sum(float(r['seconds']) for r in run.values()) / 60, 1),
						  format_cell(soc, 3), format_cell(makespan, 3), format_cell(mean([number(r, 'max_group') for r in solved]), 1),
						  format_cell(mean([number(r, 'groups') for r in run.values()]), 1), format_cell(mean([number(r, 'replanned') for r in run.values()]), 1)])
	header = ['Set', 'Method', 'Success', 'Runtime (min)', 'SoC ratio', 'Makespan ratio', 'Max sub-inst.', '# Sub-inst.', 'Recomp.']
	write_table(header, table[1:], os.path.join(out, 'table_methods'),
				'Table III: methods on the test and large instances (ratios over the instances all methods solve)')

# the paper's ablation table: (label, method) rows, None a rule, '' a heading, method None: not run
PAPER_ABLATIONS = [('Full (ours, PID+)', 'pid_plus'), None, ('\\multicolumn{4}{@{}l}{\\emph{Partitioning}}', ''), ('\\quad Max-modularity', 'pid'),
				   ('\\quad Iterative min-cut (Stoer--Wagner)', 'pid_stoer_wagner'), ('\\quad Iterative min-cut (Karger)', 'pid_karger'),
				   ('\\quad Connected components only', 'pid_components'), ('\\quad Runtime-aware cuts', 'pid_runtime'),
				   ('\\multicolumn{4}{@{}l}{\\emph{Edge weights}}', ''), ('\\quad $P_{npc}$', 'pid'), ('\\quad Regression-corrected $P_{npc}$', 'pid_corrected'),
				   ('\\quad Unweighted (ID-style)', 'naive_time'), ('\\quad Shared cells only', 'naive_space'),
				   ('\\multicolumn{4}{@{}l}{\\emph{Collision resolution}}', ''), ('\\quad Same-cost replan, then merge', 'pid_avoid'),
				   ('\\quad Moving-obstacle replan', None), ('\\quad Randomized restart', 'pid_restart'), ('\\quad Merge only', 'pid'),
				   ('\\multicolumn{4}{@{}l}{\\emph{Search}}', ''), ('\\quad Conflict-avoiding one-agent paths', 'pid_paths'),
				   ('\\quad Race against the whole instance', 'pid_race')]
PAPER_FAMILIES = [('Empty', ('empty',)), ('Random', ('random',)), ('Maze', ('maze',)), ('Room', ('room',)), ('Warehouse', ('warehouse',)),
				  ('City / game', ('city', 'game')), None, ('All', MAP_FAMILIES)]

def bold_best(header, rows, skip=('Oracle', 'All')):
	'''Bolds the best shown value of each column whose header has an arrow (ties too); rows labeled `skip` are bounds
	or totals, not contenders.'''
	value = lambda cell: float(re.match(r'-?[\d.]+', cell).group()) if re.match(r'-?[\d.]+', cell) else None
	contenders = [row for row in rows if row and len(row) > 1 and row[0] not in skip]
	for k, name in enumerate(header.split(' & ')):
		sign = 1 if '\\uparrow' in name else -1 if '\\downarrow' in name else 0
		values = [value(row[k]) for row in contenders if value(row[k]) is not None]
		if sign and values:
			best = max(sign * v for v in values)
			for row in contenders:
				if value(row[k]) is not None and sign * value(row[k]) == best:
					row[k] = '\\textbf{' + row[k] + '}'
	return rows

def write_tabular(path, columns, header, rows):
	'''A booktabs tabular; a None row is a rule.'''
	rows = bold_best(header, [list(row) if row else row for row in rows])
	lines = ['\\begin{tabular}{@{}' + columns + '@{}}', '\\toprule', header + ' \\\\', '\\midrule']
	lines += ['\\midrule' if row is None else ' & '.join(row) + ' \\\\' for row in rows] + ['\\bottomrule', '\\end{tabular}']
	with open(path, 'w') as f:
		f.write('\n'.join(lines) + '\n')

def cpu_seconds(row):
	'''Solver, selection and decomposition seconds, at least the wall time (a failed run records none); a parallel
	portfolio runs ten solvers until the first finishes.'''
	if row['method'] == 'whole':
		return float(row['seconds']) * (10 if row['policy'] == 'portfolio' else 1)
	return max(sum(number(row, k) for k in ('solve', 'select', 'decompose') if row[k] != ''), float(row['seconds']))

def speedup(base, run, resamples=1000, seed=0):
	'''Total seconds of `base` over `run` on their common instances, with a paired bootstrap 95% interval.'''
	common = sorted(set(base) & set(run))
	if not common:
		return np.nan, np.nan, np.nan
	a, b = (np.array([float(r[i]['seconds']) for i in common]) for r in (base, run))
	draws = np.random.default_rng(seed).integers(len(common), size=(resamples, len(common)))
	ratios = a[draws].sum(1) / b[draws].sum(1)
	return a.sum() / b.sum(), *np.percentile(ratios, [2.5, 97.5])

def paper_methods(rows, policy, best, out):
	'''tab:id over all instances: runtime and CPU are mean seconds per instance (failures at the limit); speedup: total
	runtime of the best single solver over the method's, with a bootstrap 95% interval.'''
	# rows of the methods that ran; with a fixed solver as the policy, it replaces the selector
	runs = [(label if policy == 'selector' else label.replace('Selector + ', ''), select(rows, m, policy if p == 'selector' else p))
			for label, m, p in PAPER_METHODS]
	runs = [(label, run) for label, run in runs if run]
	present = [run for _, run in runs if run]
	base = select(rows, 'whole', 'bcp2')
	common = set.intersection(*(set(i for i, r in run.items() if r['solved'] == '1') for run in present)) if present else set()
	table = []
	for label, run in runs:
		solved = [r for r in run.values() if r['solved'] == '1']
		min_makespan = {i: np.nanmin([number(other[i], 'makespan') for other in present]) for i in common}
		decomposed = [format_cell(mean([number(r, 'max_group') for r in solved]), 1), format_cell(mean([number(r, 'groups') for r in run.values()]), 1),
					  format_cell(mean([number(r, 'replanned') for r in run.values()]), 1)] if run[next(iter(run))]['method'] not in ('whole', 'single') else ['--'] * 3
		ratio, low, high = speedup(base, run)
		table.append([label, format_cell(len(solved) / len(run)), format_cell(np.mean([float(r['seconds']) for r in run.values()]), 1),
					  format_cell(np.mean([cpu_seconds(r) for r in run.values()]), 1),
					  '--' if np.isnan(ratio) else '{:.2f} [{:.2f}, {:.2f}]'.format(ratio, low, high),
					  format_cell(mean([number(run[i], 'soc') / best[i] for i in common if i in best]), 3),
					  format_cell(mean([number(run[i], 'makespan') / min_makespan[i] for i in common]), 3)] + decomposed)
	write_tabular(os.path.join(out, 'tab_id.tex'), 'lccccccccc', 'Method & Success $\\uparrow$ & Runtime (s) $\\downarrow$ & CPU (s) $\\downarrow$ & '
				  'Speedup [95\\% CI] $\\uparrow$ & SoC ratio $\\downarrow$ & Makespan ratio $\\downarrow$ & Max sub-inst.\\ $\\downarrow$ & '
				  '\\# Sub-inst. & Recomp.\\ $\\downarrow$', table)

def paper_ablations(rows, policy, out):
	'''tab:pid-ablation on the ablation instances: runtime is the mean seconds per instance.'''
	instances = {r['instance'] for r in rows if r['method'] not in {m for m, _, _ in MAIN} and r['policy'] == policy}
	table = []
	for entry in PAPER_ABLATIONS:
		if entry is None or entry[1] == '':
			table.append(entry and [entry[0]])
			continue
		label, method = entry
		run = {i: r for i, r in select(rows, method, policy).items() if i in instances} if method else {}
		if run:
			table.append([label, format_cell(np.mean([r['solved'] == '1' for r in run.values()])), format_cell(np.mean([float(r['seconds']) for r in run.values()]), 1),
						  format_cell(mean([number(r, 'replanned') for r in run.values()]), 1)])
	write_tabular(os.path.join(out, 'tab_pid_ablation.tex'), 'lccc', 'Variant & Success $\\uparrow$ & Runtime (s) $\\downarrow$ & Recomp. $\\downarrow$', table)

def paper_calibration(pairs, out):
	table = []
	for entry in PAPER_FAMILIES:
		if entry is None:
			table.append(None)
			continue
		label, families = entry
		subset = [p for p in pairs if p['family'] in families]
		naive, empirical = (np.array([float(p[k]) for p in subset]) for k in ('naive', 'empirical'))
		with warnings.catch_warnings():
			warnings.simplefilter('ignore')
			r, rho = (scipy.stats.pearsonr(naive, empirical)[0], scipy.stats.spearmanr(naive, empirical)[0]) if len(subset) > 2 else (np.nan, np.nan)
		table.append([label, format_cell(r), format_cell(rho), format_cell(np.abs(naive - empirical).mean(), 3) if subset else '--', str(len(subset))])
	write_tabular(os.path.join(out, 'tab_npc.tex'), 'lcccc', 'Map type & Pearson $r$ $\\uparrow$ & Spearman $\\rho$ $\\uparrow$ & MAE $\\downarrow$ & \\# pairs', table)

def ablations_table(rows, policy, out):
	ablation_methods = {r['method'] for r in rows} - {m for m, _, _ in MAIN}
	instances = {r['instance'] for r in rows if r['method'] in ablation_methods and r['policy'] == policy}
	if not instances:
		return print('skipping the ablations: no ablation rows')
	table = []
	for group, variants in ABLATIONS:
		for method, label in variants:
			run = {i: r for i, r in select(rows, method, policy).items() if i in instances}
			if run:
				table.append([group, label, format_cell(np.mean([r['solved'] == '1' for r in run.values()])),
							  format_cell(sum(float(r['seconds']) for r in run.values()) / 60, 1), format_cell(mean([number(r, 'replanned') for r in run.values()]), 1)])
		table.append(None)
	write_table(['Component', 'Variant', 'Success', 'Runtime (min)', 'Recomp.'], table[:-1], os.path.join(out, 'table_ablations'),
				'Table IV: ablations on {} instances'.format(len(instances)))

def calibration_table(pairs, out):
	table = []
	for family in MAP_FAMILIES + ('All',):
		subset = [p for p in pairs if family == 'All' or p['family'] == family]
		if not subset:
			continue
		naive, empirical = (np.array([float(p[k]) for p in subset]) for k in ('naive', 'empirical'))
		with warnings.catch_warnings():
			warnings.simplefilter('ignore')
			pearson, spearman = (scipy.stats.pearsonr(naive, empirical)[0], scipy.stats.spearmanr(naive, empirical)[0]) if len(subset) > 1 else (np.nan, np.nan)
		table.append([family, format_cell(pearson), format_cell(spearman), format_cell(np.abs(naive - empirical).mean(), 3), str(len(subset)),
					  format_cell(np.mean([p['sampler'] == 'uniform' for p in subset]))])
	write_table(['Map family', 'Pearson r', 'Spearman rho', 'MAE', '# pairs', 'Uniform'], table, os.path.join(out, 'table_calibration'),
				'Table II: naive vs empirical collision probability')

def calibration_figure(pairs, out):
	fig, ax = plt.subplots(figsize=(4.2, 4.2))
	ax.plot([0, 1], [0, 1], color=TEXT_2, linewidth=1, linestyle='--')
	for family in MAP_FAMILIES:
		color = FAMILY_COLORS[family]
		if any(p['family'] == family for p in pairs):
			ax.scatter([], [], s=22, color=color, label=family)
		for filled in (True, False):
			subset = [p for p in pairs if p['family'] == family and (p['sampler'] == 'uniform') == filled]
			ax.scatter([float(p['naive']) for p in subset], [float(p['empirical']) for p in subset], s=22, linewidths=1.2, alpha=0.8,
					   facecolors=color if filled else 'none', edgecolors=color)
	ax.scatter([], [], s=22, facecolors=TEXT_2, edgecolors=TEXT_2, label='uniform sampler')
	ax.scatter([], [], s=22, facecolors='none', edgecolors=TEXT_2, label='solver / mixed')
	ax.set(xlabel='Naive collision probability', ylabel='Empirical collision probability', xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), aspect='equal')
	ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False)
	save_both(fig, os.path.join(out, 'calibration'))

def save_both(fig, base):
	fig.tight_layout()
	for extension in ('png', 'pdf'):
		fig.savefig(base + '.' + extension, dpi=150, bbox_inches='tight')
	plt.close(fig)
	print('wrote', base + '.png/.pdf')

def coverage(rows, policy, out):
	'''summary.tex: a sentence on how many instances the results cover, for a snapshot of a run still going.'''
	runs = [select(rows, m, policy if p == 'selector' else p) for _, m, p in PAPER_METHODS]
	runs = [run for run in runs if run]
	everyone = set.intersection(*(set(run) for run in runs)) if runs else set()
	sets = {s: sum(1 for r in rows if r['method'] == 'whole' and r['policy'] == 'bcp2' and r['set'] == s) for s in ('test', 'large')}
	done = {s: sum(1 for i in everyone if next(r for r in rows if r['instance'] == i)['set'] == s) for s in ('test', 'large')}
	with open(os.path.join(out, 'summary.tex'), 'w') as f:
		f.write('These results cover the {} instances ({} of the {} test and {} of the {} large ones) on which every method '
				'in Table~\\ref{{tab:id}} had finished when this version was written.\n'.format(
					len(everyone), done['test'], sets['test'], done['large'], sets['large']))

def race_table(rows, policy, out):
	'''tab:race: what decomposition itself contributes: how often it won the race against the whole instance, and the
	instances it solves that the selector alone or every solver at once (portfolio) does not.'''
	alone, portfolio = select(rows, 'whole', policy), select(rows, 'whole', 'portfolio')
	table = []
	for label, method in (('PID', 'pid'), ('PID + race', 'pid_race'), ('PID+', 'pid_plus')):
		run = select(rows, method, policy)
		if not run:
			continue
		solved = {i for i, r in run.items() if r['solved'] == '1'}
		by_decomposition = {i for i in solved if run[i].get('winner', '') in ('', 'decomposition')}
		unsolved = lambda baseline: {i for i in run if i in baseline and baseline[i]['solved'] != '1'}
		table.append([label, str(len(solved)), str(len(by_decomposition)),
					  '{} / {}'.format(len(by_decomposition & unsolved(alone)), len(unsolved(alone))),
					  '{} / {}'.format(len(by_decomposition & unsolved(portfolio)), len(unsolved(portfolio)))])
	if table:
		header = ['Method', 'Solved', 'By decomposition', 'Unsolved by the selector alone', 'Unsolved by the portfolio']
		write_tabular(os.path.join(out, 'tab_race.tex'), 'lcccc', ' & '.join(header), table)
		write_table(header, table, os.path.join(out, 'table_race'), 'What decomposition contributes (solved by decomposition / unsolved by the baseline)')

def paired_figure(rows, policy, out):
	'''Per instance seconds of PID+ against Standley's ID and the best single solver, colored by map family.'''
	ours = select(rows, 'pid_plus', policy) or select(rows, 'pid', policy)
	others = [('ID (Standley)', select(rows, 'standley', policy)), ('Best single solver', select(rows, 'whole', 'bcp2'))]
	others = [(label, run) for label, run in others if run]
	if not ours or not others:
		return
	fig, axes = plt.subplots(1, len(others), figsize=(4.2 * len(others), 4.2), squeeze=False)
	for ax, (label, run) in zip(axes[0], others):
		common = sorted(set(ours) & set(run))
		for family in MAP_FAMILIES:
			mine = [i for i in common if map_family(i) == family]
			ax.scatter([float(run[i]['seconds']) for i in mine], [float(ours[i]['seconds']) for i in mine], s=8, alpha=0.6,
					   color=FAMILY_COLORS[family], label=family)
		ax.plot([1e-2, 400], [1e-2, 400], color=TEXT_2, linewidth=1, linestyle='--')
		ax.set(xscale='log', yscale='log', xlabel=label + ' (s)', ylabel='PID+ (s)', aspect='equal')
	axes[0][0].legend(fontsize=7, loc='upper left', markerscale=2)
	save_both(fig, os.path.join(out, 'paired'))

def solved_figure(rows, policy, out):
	'''Instances solved within each time budget, over every map and both sets (a cactus plot).'''
	runs = [(label, select(rows, m, policy if p == 'selector' else p)) for m, p, label in MAIN if m in FIGURE_METHODS and p != 'bcp2' or (m, p) == ('whole', 'bcp2')]
	runs = [(label, run) for label, run in runs if run]
	fig, ax = plt.subplots(figsize=(6, 4))
	for (label, run), color, marker in zip(runs, (SERIES_1, SERIES_2, SERIES_3, SERIES_4, SERIES_5, SERIES_7, SERIES_8), 'osD^vPX'):
		seconds = np.sort([float(r['seconds']) for r in run.values() if r['solved'] == '1'])
		ax.step(seconds, np.arange(1, len(seconds) + 1), where='post', color=color, label='{} ({})'.format(label, len(seconds)),
				marker=marker, markevery=max(len(seconds) // 6, 1), markersize=4)
	ax.set(xscale='log', xlabel='Seconds', ylabel='Instances solved', xlim=(1e-2, 300))
	ax.legend(fontsize=7, loc='upper left')
	save_both(fig, os.path.join(out, 'solved'))

def groups_table(groups, out, repicked={}):
	'''tab:groups: the selector against always-bcp2 and the oracle on PID's sub-instances; repicked: {name: picks_NAME.csv
	rows}, other selectors' picks of the same groups.'''
	solvers = [k for k in groups[0] if k not in ('instance', 'group', 'agents', 'pick', 'predicted')]
	times = np.array([[float(g[s]) if g[s] != '' else np.nan for s in solvers] for g in groups])
	limit = np.nanmax(times) if np.isfinite(times).any() else 1.
	capped = np.where(np.isnan(times), limit, times)
	picks = {'Always bcp2': [solvers.index('bcp2')] * len(groups)}
	picks['Selector (small, 1 network)' if repicked else 'Selector'] = [solvers.index(g['pick']) for g in groups]
	for name, rows in repicked.items():
		pick = {(r['instance'], r['group']): r['pick'] for r in rows}
		if all((g['instance'], g['group']) in pick for g in groups):
			picks['Selector ({}, 5 networks)'.format(name) if name == 'full' else 'Selector ({})'.format(name)] = [
				solvers.index(pick[g['instance'], g['group']]) for g in groups]
	picks['Oracle'] = list(np.argmin(capped, axis=1))
	rows = []
	for label, pick in picks.items():
		chosen = capped[np.arange(len(groups)), pick]
		rows.append([label, format_cell(np.mean(np.array(pick) == np.argmin(capped, axis=1))),
					 format_cell(np.mean(~np.isnan(times[np.arange(len(groups)), pick]))), format_cell(chosen.sum(), 1)])
	write_tabular(os.path.join(out, 'tab_groups.tex'), 'lccc', 'Policy & Accuracy $\\uparrow$ & Coverage $\\uparrow$ & Runtime (s) $\\downarrow$', rows)
	write_table(['Policy', 'Accuracy', 'Coverage', 'Runtime (s)'], rows, os.path.join(out, 'table_groups'),
				'Selector on {} sub-instances of {} instances (unsolved at the limit)'.format(len(groups), len({g['instance'] for g in groups})))

def scaling_figure(rows, policy, out):
	# PID too; colours of the other methods as in the other figures
	runs = [(label, select(rows, m, policy if p == 'selector' else p)) for m, p, label in MAIN if m in FIGURE_METHODS + ('pid',) and p != 'bcp2' or (m, p) == ('whole', 'bcp2')]
	runs = [(label, run, color, marker) for (label, run), color, marker
			in zip(runs, [SERIES_1, SERIES_2, SERIES_3, SERIES_4, SERIES_5, SERIES_7, SERIES_6, SERIES_8], 'osD^vPhX') if run]
	counts = sorted({agent_count(i) for _, run, _, _ in runs for i in run})
	edges = [50, 100, 150, 200, 300, 400, 500, np.inf]
	bins = [[c for c in counts if (edges[k - 1] if k else 0) < c <= edges[k]] for k in range(len(edges))]
	bins = [b for b in bins if b]
	labels = ['{}-{}'.format(b[0], b[-1]) if len(b) > 1 else str(b[0]) for b in bins]
	fig, axes = plt.subplots(1, 2, figsize=(10, 4))
	for label, run, color, marker in runs:
		columns = [[r for i, r in run.items() if agent_count(i) in b] for b in bins]
		xs = [k for k, c in enumerate(columns) if c]
		axes[0].plot(xs, [np.mean([r['solved'] == '1' for r in columns[k]]) for k in xs], marker=marker, color=color, markersize=5, label=label)
		axes[1].plot(xs, [np.mean([float(r['seconds']) for r in columns[k]]) for k in xs], marker=marker, color=color, markersize=5, label=label)
	for ax, title, ylabel in zip(axes, (r'Success rate $\uparrow$', r'Mean runtime $\downarrow$'), ('Fraction solved', 'Seconds (failures at the time limit)')):
		ax.set_title(title, fontsize=plt.rcParams['axes.labelsize'], fontweight='normal')
		ax.set_xlabel('Number of agents')
		ax.set_ylabel(ylabel)
		ax.set_xticks(range(len(bins)), labels)
	axes[0].set_ylim(-0.02, 1.02)
	axes[1].set_yscale('log')
	axes[0].legend(fontsize=8, loc='lower left')
	save_both(fig, os.path.join(out, 'scaling'))

if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('experiment', help='decomposition_experiment.py output folder')
	parser.add_argument('--benchmark', help='MAPF Benchmarking results.csv, for the best known SoC')
	parser.add_argument('--out', help='default: <experiment>/report')
	parser.add_argument('--policy', default='selector', help='the policy of the selector rows')
	args = parser.parse_args()
	out = args.out or os.path.join(args.experiment, 'report')
	os.makedirs(out, exist_ok=True)
	rows = read_csv(os.path.join(args.experiment, 'results.csv'))
	# a naive probability of nan: path counts that overflowed (orz900d, before that was fixed)
	pairs = [p for p in read_csv(os.path.join(args.experiment, 'calibration.csv')) or [] if p['empirical'] != '' and np.isfinite(float(p['naive']))]
	paper = os.path.join(out, 'paper')
	os.makedirs(paper, exist_ok=True)
	if rows:
		best = best_known(args.benchmark) if args.benchmark else {}
		methods_table(rows, args.policy, best, out)
		ablations_table(rows, args.policy, out)
		scaling_figure(rows, args.policy, out)
		paired_figure(rows, args.policy, out)
		solved_figure(rows, args.policy, out)
		paper_methods(rows, args.policy, best, paper)
		race_table(rows, args.policy, paper)
		coverage(rows, args.policy, paper)
		paper_ablations(rows, args.policy, paper)
	if pairs:
		calibration_table(pairs, out)
		calibration_figure(pairs, out)
		paper_calibration(pairs, paper)
	groups = read_csv(os.path.join(args.experiment, 'groups.csv'))
	if groups:
		repicked = {os.path.basename(p)[len('picks_'):-len('.csv')]: read_csv(p) for p in sorted(glob.glob(os.path.join(args.experiment, 'picks_*.csv')))}
		groups_table(groups, paper, repicked)
	for figure in ('scaling.pdf', 'calibration.pdf', 'paired.pdf', 'solved.pdf'):
		if os.path.exists(os.path.join(out, figure)):
			shutil.copy(os.path.join(out, figure), paper)

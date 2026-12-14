#!/usr/bin/env python3
"""Recalculate JaxNav paper summaries from the local archived scene units.

This is an independent accounting check, not a simulator or optimizer replay.
The pinned hashes below were computed when this review script was written;
they establish subsequent integrity, not an external timestamp of the data.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections import Counter, deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEEP = 'outputs/jaxnav-deep-frozen-root-20261205/outputs/jaxnav-deep-final-20261205'
EXT = 'outputs/external-baseline-jaxnav-v2-20261205'
DEEP_SEAL = 'outputs/jaxnav-deep-frozen-root-20261205/configs/jaxnav_deep_final_seal.json'
EXT_SEAL = 'configs/external_baseline_jaxnav_v2_seal.json'
PROTOCOL = 'configs/external_baseline_jaxnav_v2_protocol.json'
SPEC = 'configs/jaxnav_external_comparison_protocol_20261205.json'
PINNED = {
    f'{DEEP}/report.json': '2660a03ea0aa1e11f2db00f3eaad3b116efd6851234fbc626746e039b0fc6c79',
    DEEP_SEAL: 'ec81da3b7edffd5f958b21dd3e490f20f27e9d0591093ce2ed3ab7788595ae7e',
    f'{EXT}/external-analysis.json': 'f521fbe802db5e370978d2013fe4cbe122d4b786335453340231ee2f033751a9',
    EXT_SEAL: '454a43dd1093aaeab3ab180fa24074cd4f98902546b9c2a75ce0ab5f33195cd4',
    PROTOCOL: '85e2979bc96c7d18bf621d6f3b213a70ac0acb4ae3876d137ab414aa79c6a37e',
    SPEC: '8cc6190c275311519c6c5ecaea3d491322a454fd651617afbeff26f67daf8bda',
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads((ROOT / path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, *, tol=1e-8, message='numerical discrepancy'):
    require(np.allclose(a, b, atol=tol, rtol=0), f'{message}: {a!r} != {b!r}')


def unit_index(location, seal_path):
    seal = load(seal_path)
    expected = set(seal['assessment_seeds'])
    found = {}
    for status_file in (ROOT / location / 'retrieved').rglob('status.json'):
        status = json.loads(status_file.read_text())
        seed = status['seed']
        require(seed in expected and seed not in found, f'duplicate/unexpected seed {seed}')
        require(status['status'] == 'complete' and status['seal_sha256'] == PINNED[seal_path],
                f'bad status/seal for {seed}')
        manifest = json.loads((status_file.parent / 'manifest.json').read_text())
        results = status_file.parent / 'results.json'
        require(digest(results) == manifest['files']['results.json'], f'unit digest mismatch {seed}')
        found[seed] = json.loads(results.read_text())
    require(set(found) == expected, f'{location}: missing archived units')
    return found


def costs_from_states(states):
    """Independent BFS on the admissible graph of within-triad transpositions."""
    permutations = list(itertools.permutations(range(3)))
    states = [tuple(s) for s in states]
    require(len(states) == len(set(states)) and (0, 0) in states, 'invalid catalogue')
    d = {states.index((0, 0)): 0}
    q = deque(d)
    while q:
        i = q.popleft()
        for j, t in enumerate(states):
            changed = [b for b in range(2) if states[i][b] != t[b]]
            if len(changed) != 1:
                continue
            b = changed[0]
            if sum(x != y for x, y in zip(permutations[states[i][b]], permutations[t[b]])) != 2:
                continue
            if j not in d:
                d[j] = d[i] + 1
                q.append(j)
    require(len(d) == len(states), 'disconnected catalogue')
    return np.array([d[i] * .01 for i in range(len(states))])


def bootstrap(values, seed, family, alpha, repetitions=10000):
    values = np.asarray(values, dtype=float)
    if np.ptp(values) == 0:
        return None
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, repetitions, 512):
        count = min(start + 512, repetitions) - start
        draw = rng.integers(0, len(values), size=(count, len(values)))
        means.extend(values[draw].mean(axis=1))
    tail = alpha / (2 * family)
    return [float(np.quantile(means, tail)), float(np.quantile(means, 1-tail))]


def check_interval(actual, expected, label):
    if expected is None:
        require(actual is None, f'{label}: expected no interval')
    else:
        require(actual is not None, f'{label}: missing interval')
        close(actual, expected, tol=1e-10, message=label)


def check_deep(data, units, seal):
    out = {}
    protocol = load(PROTOCOL)
    cost_by_group = {(context, access): costs_from_states(protocol['plans'][f'jaxnav/{context}/{access}']['states'])
                     for context in ('isolated', 'shared') for access in ('full', 'restricted')}
    for key, rows in data['records'].items():
        context, access, design = key.split('/')
        require(len(rows) == 200 and len({r['seed'] for r in rows}) == 200, f'{key}: count')
        diagnostics, cover, interaction = Counter(), 0, 0
        differences = {name: [] for name in ('best_observed', 'point_estimate')}
        untested = 0
        for row in rows:
            raw = units[row['seed']][context]
            ref, cost = np.asarray(row['reference']), np.asarray(row['costs'])
            close(ref, raw['reference'], message=f'{key}/{row["seed"]}: reference')
            view = raw['views'][access][design]
            close(cost, cost_by_group[context, access], message='cost')
            net = ref - cost
            for name, selected_index in row['selected'].items():
                require(selected_index == view['scores'][name]['selected'], 'archived selected target mismatch')
                close(row['regret'][name], float(np.max(net)-net[selected_index]), message='individual regret')
            for name in differences:
                selected, other = row['selected']['conditioned'], row['selected'][name]
                require(selected == view['selection']['conditioned'], 'CORA proposal mismatch')
                d = float(net[other] - net[selected])
                differences[name].append(d)
                close(row['regret']['conditioned'] - row['regret'][name], d, message='paired regret')
            gain = ref - ref[0] - cost
            ints = row['intervals']
            covered = all(lo-1e-7 <= gain[int(i)] <= hi+1e-7 for i,(lo,hi) in ints.items())
            require(covered == row['simultaneous_coverage'], 'coverage mismatch')
            require(len(ints) == row['finite_targets'], 'finite interval count mismatch')
            threshold = seal['calibration_bounds'][context]['threshold']
            lower, upper = row['h3_minimax_residual_lower'], row['h3_minimax_residual_upper']
            label = 'satisfied' if upper <= threshold else ('violated' if lower > threshold else 'numerically_uncertain')
            require(label == row['h3_diagnostic'], 'H3 diagnostic mismatch')
            nonzero = any(abs(x) > 1e-5 for x in row['interaction_contrasts'])
            require(nonzero == row['interaction_nonzero'], 'interaction mismatch')
            actual_untested = row['selected']['conditioned'] not in view['experiments']
            require(actual_untested == row['untested'], 'untested mismatch')
            diagnostics[label] += 1
            cover += covered
            interaction += nonzero
            untested += actual_untested
        summary = data['summary'][key]
        require(dict(diagnostics) == summary['h3_diagnostic_counts'], 'H3 counts mismatch')
        require(cover == summary['simultaneous_finite_coverage'], 'coverage count mismatch')
        require(interaction == summary['interaction_nonzero'], 'interaction count mismatch')
        require(untested == summary['untested_selected'], 'untested count mismatch')
        item = {'n': len(rows), 'h3': dict(diagnostics), 'covered': cover,
                'interaction_nonzero': interaction, 'untested_selected': untested}
        if access == 'restricted' and design == 'decision':
            item['paired'] = {}
            for i, (name, diff) in enumerate(differences.items()):
                orig = summary['primary_comparisons']['conditioned_minus_' + name]
                ci = bootstrap(diff, 27910324+i, 8, .04)
                check_interval(ci, orig['scene_bootstrap_interval'], f'{key}/{name} bootstrap')
                close(np.mean(diff), orig['mean_bounds'][0], tol=1e-10, message='paired mean')
                a = np.asarray(diff)
                item['paired'][name] = {'mean': float(np.mean(diff)), 'interval': ci,
                                        'cora_better': int((a < -1e-10).sum()),
                                        'cora_worse': int((a > 1e-10).sum()),
                                        'ties': int((np.abs(a) <= 1e-10).sum())}
        out[key] = item
    return out


def check_external(data, units, protocol, spec):
    out = {}
    compare = {'restricted_12': ['capped_rage', 'alieva_single_phase'],
               'full_100': ['od_linbai', 'sequential_halving', 'alieva_multiphase'],
               'full_256': ['od_linbai', 'sequential_halving', 'alieva_multiphase', 'zhu_fixed_budget']}
    for key, rows in data['records'].items():
        context, group = key.split('/')
        access = 'restricted' if group == 'restricted_12' else 'full'
        budget = int(group.split('_')[1])
        plan = protocol['plans'][f'jaxnav/{context}/{access}']
        cost = costs_from_states(plan['states'])
        targets, permitted, base = set(plan['targets']), set(plan['accessible']), plan['baseline']
        require(len(rows) == 200 and len({r['seed'] for r in rows}) == 200, f'{key}: count')
        means = {}
        ds = {name: [] for name in compare[group]}
        statuses = Counter()
        for row in rows:
            reference = np.asarray(units[row['seed']][context]['reference'])
            net = reference - cost
            oracle = max(net[list(targets)])
            statuses[row['cora_status']] += 1
            for name, result in row['methods'].items():
                chosen = result['selected']
                require(chosen in targets and len(result['queries']) <= budget, 'access/budget violation')
                for step, query in enumerate(result['queries']):
                    require(query['step'] == step and query['index'] in permitted, 'query access')
                    require(abs(query['value'] - reference[query['index']]) <= 1e-6, 'query value')
                close(result['regret'], oracle-net[chosen], message='regret')
                close(result['gain'], net[chosen]-net[base], message='gain')
                require(result['harmful'] == bool(net[chosen]-net[base] < -1e-8), 'harmful flag')
                require(result['abstained'] == (chosen == base), 'status quo flag')
                require(result['untested'] == (chosen not in {q['index'] for q in result['queries']}), 'untested flag')
                means.setdefault(name, []).append(result['regret'])
            for name in compare[group]:
                ds[name].append(row['methods']['cora']['regret'] - row['methods'][name]['regret'])
        summary = data['summary'][key]
        require(dict(statuses) == summary['model_status'], 'model status counts')
        for name, vals in means.items():
            close(np.mean(vals), summary['methods'][name]['mean_regret'], tol=1e-10, message=f'{name} mean')
        item = {'n': len(rows), 'statuses': dict(statuses),
                'mean_regrets': {name: float(np.mean(vals)) for name, vals in means.items()}, 'paired': {}}
        for i, (name, d) in enumerate(ds.items()):
            stats = summary['paired_cora_minus'][name]
            ci = bootstrap(d, spec['analysis']['paired_interval']['seed']+i,
                           {'restricted_12':4, 'full_100':6, 'full_256':8}[group], .05)
            check_interval(ci, stats['bootstrap']['scene_bootstrap_interval'], f'{key}/{name} bootstrap')
            close(np.mean(d), stats['mean'], tol=1e-10, message='external paired mean')
            item['paired'][name] = {'mean': float(np.mean(d)), 'interval': ci}
        out[key] = item
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='write JSON; never overwrite')
    args = parser.parse_args()
    for name, expected in PINNED.items():
        require(digest(ROOT / name) == expected, f'pinned hash mismatch: {name}')
    deep, ext = load(f'{DEEP}/report.json'), load(f'{EXT}/external-analysis.json')
    require(deep['seal_sha256'] == PINNED[DEEP_SEAL] and ext['seal_sha256'] == PINNED[EXT_SEAL], 'analysis/seal mismatch')
    deep_seal, ext_seal, protocol, spec = load(DEEP_SEAL), load(EXT_SEAL), load(PROTOCOL), load(SPEC)
    require(ext_seal['protocol_sha256'] == PINNED[PROTOCOL] and ext_seal['comparison_spec_sha256'] == PINNED[SPEC], 'protocol/seal mismatch')
    deep_units, ext_units = unit_index(DEEP, DEEP_SEAL), unit_index(EXT, EXT_SEAL)
    result = {'status': 'passed', 'pinned_sha256': PINNED,
              'deep': check_deep(deep, deep_units, deep_seal),
              'external': check_external(ext, ext_units, protocol, spec),
              'limitations': ['Hashes attest current archive integrity, not independent historical timestamp.',
                  'The check does not rerun simulators, optimizers, LPs, H3 residual solvers, or recompute factorial contrasts from catalogue.',
                  'Bootstrap intervals condition on fixed calibration and rely on the registered approximate percentile method.',
                  'An available one-scene replay and the original source snapshots are separate from this check.']}
    if args.output:
        require(not args.output.exists(), 'Refusing to overwrite output')
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

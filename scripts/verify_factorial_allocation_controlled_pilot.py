"""Independently recheck every controlled-pilot outcome and summary.

This verifies the supplied simulated data, selections and arithmetic. It does
not establish physical validity, independent preregistration, or total cost.
"""
from __future__ import annotations

import argparse
import hashlib
from itertools import product
import json
import math
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _close(actual, expected, label: str, tolerance: float = 1e-10) -> None:
    if not np.allclose(actual, expected, rtol=0, atol=tolerance):
        raise ValueError('inconsistent ' + label)


def _bootstrap(values: np.ndarray, seed: np.random.SeedSequence, n: int) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = []
    for offset in range(0, n, 100):
        indexes = rng.integers(0, len(values), size=(min(100, n-offset), len(values)))
        draws.extend(values[indexes].mean(axis=1))
    return np.quantile(draws, [.025, .975]).tolist()


def _wilson(successes: int, total: int) -> list[float]:
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1 + z*z/total
    center = (proportion + z*z/(2*total)) / denominator
    half = z*math.sqrt(proportion*(1-proportion)/total + z*z/(4*total*total))/denominator
    return [max(0., center-half), min(1., center+half)]


def verify(folder: Path) -> dict:
    folder = Path(folder)
    freeze_path = folder/'freeze.json'
    freeze = json.loads(freeze_path.read_text())
    if freeze.get('format') != 'cora-factorial-allocation-local-freeze-v1':
        raise ValueError('invalid freeze')
    for name in ('pilot.py', 'factorial_star_subgaussian.py', 'protocol.json'):
        if sha(folder/name) != freeze['source_sha256'][name]:
            raise ValueError('changed frozen source')
    config = json.loads((folder/'protocol.json').read_text())
    report = json.loads((folder/'results.json').read_text())
    started = json.loads((folder/'run_started.json').read_text())
    if (report.get('format') != 'cora-factorial-allocation-controlled-pilot-result-v1'
            or report['freeze_sha256'] != sha(freeze_path) or report['protocol'] != config
            or started.get('status') != 'started' or started.get('freeze_sha256') != sha(freeze_path)
            or report['runtime']['numpy'] != np.__version__):
        raise ValueError('protocol, format or NumPy version mismatch')
    expected_cells = {(s['groups'], n, c) for s in config['settings']
                      for n in s['star_samples_per_edit'] for c in config['conditions']}
    seen = set()
    total_trials = 0
    all_outcomes = 0
    for cell in report['cells']:
        g = cell['groups']
        n = cell['unequal_counts'][1]
        condition = cell['condition']
        key = (g, n, condition)
        if key in seen or key not in expected_cells:
            raise ValueError('missing or duplicate cell')
        seen.add(key)
        j = config['conditions'].index(condition)
        trials = config['trials_per_cell']
        budget = 2*g*n
        if (cell['trials'] != trials or cell['logical_budget'] != budget
                or cell['unequal_counts'] != [g*n] + [n]*g
                or budget % (g+1) or cell['uniform_counts'] != [budget//(g+1)]*(g+1)
                or len(cell['trials_data']) != trials):
            raise ValueError('invalid cell budget or trials')
        sign = {'all_positive': np.ones(g), 'mixed': np.where(np.arange(g) % 2 == 0, 1., -1.),
                'all_negative': -np.ones(g), 'zero': np.zeros(g)}[condition]
        theta = sign * config['signal_total']/g
        _close(cell['true_theta'], theta, 'true effects')
        means = np.r_[config['baseline_mean'], config['baseline_mean'] + theta]
        states = np.array(list(product((0, 1), repeat=g)), dtype=float)
        cardinality = states.sum(axis=1)
        values = config['baseline_mean'] + states@theta
        if values.min() < 0 or values.max() > 1:
            raise ValueError('invalid target mean')
        _close(cell['all_targets_mean_range'], [values.min(), values.max()], 'target support')
        true_gains = states@theta
        best_gain = float(true_gains.max())
        _close(cell['true_best_gain'], best_gain, 'best gain')
        ns = np.asarray(cell['unequal_counts'])
        nu = np.asarray(cell['uniform_counts'])
        common = np.minimum(ns, nu)
        rng = np.random.default_rng(np.random.SeedSequence([config['assessment_seed'], g, n, j]))
        shared = rng.binomial(common, means, size=(trials, g+1))
        expected_unequal = (shared+rng.binomial(ns-common, means, size=(trials, g+1)))/ns
        expected_uniform = (shared+rng.binomial(nu-common, means, size=(trials, g+1)))/nu
        lam = math.sqrt(2*math.log(2*(2**g-1)/config['delta']))
        sigma = config['sigma_proxy']
        for k, item in enumerate(cell['same_target_radius_diagnostics'], 1):
            vu = sigma*sigma*(k/n+k*k/(g*n))
            vv = sigma*sigma*(k/nu[0]+k*k/nu[0])
            if item['changed_groups'] != k:
                raise ValueError('radius cardinality mismatch')
            _close([item['unequal_noise_proxy'], item['uniform_noise_proxy'], item['proxy_difference']],
                   [vu, vv, vv-vu], 'noise proxies')
            _close(vv-vu, sigma*sigma*(g-1)*k*(k-1)/budget, 'closed-form proxy difference')
            _close([item['unequal_radius'], item['uniform_radius']],
                   [lam*math.sqrt(vu), lam*math.sqrt(vv)], 'target radii')
        if len(cell['same_target_radius_diagnostics']) != g:
            raise ValueError('missing radius comparison')
        regrets = {method: [] for method in config['methods']}
        coverage_counts = [0, 0]
        for i, row in enumerate(cell['trials_data']):
            _close(row['unequal_means'], expected_unequal[i], 'unequal samples')
            _close(row['uniform_means'], expected_uniform[i], 'uniform samples')
            for alloc_index, (method, count, obs, label) in enumerate((
                    ('unequal_star', ns, expected_unequal[i], 'unequal_simultaneous_coverage'),
                    ('uniform_star', nu, expected_uniform[i], 'uniform_simultaneous_coverage'))):
                q = lam*sigma*np.sqrt(cardinality/count[1] + cardinality*cardinality/count[0])
                centers = states@(obs[1:]-obs[0])
                lowers = centers-q
                selection = row['methods'][method]['states']
                if len(selection) != g or any(x not in (0, 1) for x in selection):
                    raise ValueError('invalid selected state')
                chosen = sum(int(x) << (g-1-t) for t, x in enumerate(selection))
                _close(row['methods'][method]['lower'], lowers[chosen], 'selected lower bound')
                _close(lowers[chosen], lowers.max(), 'optimal lower bound')
                errors = centers - true_gains
                covered = bool(np.all(np.abs(errors) <= q+1e-12))
                if row[label] is not covered:
                    raise ValueError('coverage disagreement')
                coverage_counts[alloc_index] += covered
            point = [int(x > expected_uniform[i, 0]) for x in expected_uniform[i, 1:]]
            if row['methods']['point_uniform']['states'] != point:
                raise ValueError('point decision mismatch')
            direct = expected_uniform[i, 1:] - expected_uniform[i, 0]
            best_i = int(np.argmax(direct))
            direct_lower = direct[best_i] - math.sqrt(2*math.log(2*g/config['delta']))*sigma*math.sqrt(2/nu[0])
            expected_best = [int(k == best_i and direct_lower > 0) for k in range(g)]
            if row['methods']['best_observed']['states'] != expected_best:
                raise ValueError('best-observed decision mismatch')
            _close(row['methods']['best_observed']['lower'], max(0., direct_lower), 'direct lower')
            if row['methods']['status_quo']['states'] != [0]*g:
                raise ValueError('status-quo decision mismatch')
            for method in config['methods']:
                outcome = row['methods'][method]
                chosen = outcome['states']
                gain = float(np.dot(theta, chosen))
                _close(outcome['net_gain'], gain, 'gain')
                _close(outcome['regret'], best_gain-gain, 'regret')
                if (outcome['harmful'] != (gain < -1e-12)
                        or outcome['untested'] != (sum(chosen) >= 2)
                        or outcome['status_quo'] != (not any(chosen))):
                    raise ValueError('incorrect outcome flag')
                regrets[method].append(outcome['regret'])
                all_outcomes += 1
        if [cell['unequal_simultaneous_coverage'], cell['uniform_simultaneous_coverage']] != coverage_counts:
            raise ValueError('incorrect coverage totals')
        for method in config['methods']:
            outcomes = [r['methods'][method] for r in cell['trials_data']]
            summary = cell['methods'][method]
            _close(summary['mean_regret'], np.mean(regrets[method]), 'mean regret')
            _close(summary['mean_gain'], np.mean([x['net_gain'] for x in outcomes]), 'mean gain')
            if (summary['harmful'] != sum(x['harmful'] for x in outcomes)
                    or summary['adoptions'] != sum(not x['status_quo'] for x in outcomes)
                    or summary['untested_adoptions'] != sum(x['untested'] for x in outcomes)
                    or summary['logical_observations'] != (0 if method == 'status_quo' else budget)):
                raise ValueError('incorrect summary counts')
            _close(summary['harmful_wilson_95'], _wilson(summary['harmful'], trials), 'Wilson interval')
        for comparison_index, method in enumerate(('uniform_star', 'best_observed', 'point_uniform')):
            diff = np.asarray(regrets['unequal_star']) - np.asarray(regrets[method])
            paired = cell['paired'][method]
            _close(paired['mean_regret_difference'], diff.mean(), 'paired mean')
            _close(paired['bootstrap_95_unadjusted'], _bootstrap(
                diff, np.random.SeedSequence([config['bootstrap_seed'], g, n, j, comparison_index]),
                config['bootstrap_resamples']), 'bootstrap interval')
            if [paired['unequal_better'], paired['equal'], paired['unequal_worse']] != [
                    int(np.sum(diff < -1e-12)), int(np.sum(np.abs(diff) <= 1e-12)), int(np.sum(diff > 1e-12))]:
                raise ValueError('incorrect paired counts')
        total_trials += trials
    if seen != expected_cells:
        raise ValueError('incomplete cell set')
    return {'status': 'passed', 'cells': len(seen), 'independent_draws': total_trials,
            'method_outcomes': all_outcomes,
            'scope': 'synthetic data and arithmetic only; no native or full-resource validation'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.folder), indent=2))


if __name__ == '__main__':
    main()

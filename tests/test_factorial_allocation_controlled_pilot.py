from copy import deepcopy
from itertools import product
import json
import math
from pathlib import Path

import numpy as np
import pytest

from scripts import factorial_allocation_controlled_pilot as pilot


def small_config():
    config = json.loads((pilot.ROOT/'configs/factorial_allocation_controlled_pilot_20261212_v1.json').read_text())
    config['settings'] = [
        {'groups': 2, 'star_samples_per_edit': [3, 6, 9]},
        {'groups': 3, 'star_samples_per_edit': [4, 8, 12]},
    ]
    config['assessment_seed'] = 17
    config['bootstrap_seed'] = 18
    config['trials_per_cell'] = 8
    config['bootstrap_resamples'] = 20
    return config


def test_uniform_sort_matches_independent_enumeration():
    baseline, means, n, delta, sigma = .48, np.array([.6, .49, .62, .5]), 75, .05, .5
    result = pilot.uniform_star_plan(baseline, means, n, delta, sigma)
    g = len(means)
    lam = math.sqrt(2 * math.log(2 * (2**g - 1) / delta))
    lowers = []
    for states in product((0, 1), repeat=g):
        k = sum(states)
        center = sum((means[i] - baseline)*states[i] for i in range(g))
        lowers.append(center - lam*sigma*math.sqrt((k+k*k)/n))
    assert result['lower'] == pytest.approx(max(lowers))
    chosen = tuple(result['states'])
    assert lowers[list(product((0, 1), repeat=g)).index(chosen)] == pytest.approx(max(lowers))


def test_coverage_sorted_check_matches_enumeration_for_both_allocations():
    rng = np.random.default_rng(128)
    for _ in range(50):
        true = np.array([.5, .6, .4, .55])
        means = true + rng.normal(0, .1, size=4)
        for counts in (np.array([6, 6, 6, 6]), np.array([9, 3, 3, 3])):
            lam = math.sqrt(2 * math.log(2 * 7 / .05))
            expected = True
            for states in product((0, 1), repeat=3):
                k = sum(states)
                error = sum((means[i+1]-true[i+1])*states[i] for i in range(3)) - k*(means[0]-true[0])
                radius = lam * .5 * math.sqrt(k/counts[1] + k*k/counts[0])
                expected &= abs(error) <= radius + 1e-12
            assert pilot.simultaneous_coverage(means, true, counts, .05, .5) == bool(expected)


def test_all_target_means_and_budget_are_valid_and_coverage_guards_lower_bounds():
    config = small_config()
    pilot.validate_config(config)
    for setting in config['settings']:
        groups = setting['groups']
        for j, condition in enumerate(config['conditions']):
            theta = pilot.theta_for(groups, condition, config['signal_total'])
            target_means = [.5 + sum(theta[i]*x[i] for i in range(groups))
                            for x in product((0, 1), repeat=groups)]
            assert min(target_means) >= 0 and max(target_means) <= 1
            cell = pilot.evaluate_cell(config, groups, setting['star_samples_per_edit'][0], condition, j)
            assert sum(cell['unequal_counts']) == sum(cell['uniform_counts']) == cell['logical_budget']
            assert cell['all_targets_mean_range'] == pytest.approx([min(target_means), max(target_means)])
            for row in cell['trials_data']:
                for method, flag in (('unequal_star', 'unequal_simultaneous_coverage'),
                                     ('uniform_star', 'uniform_simultaneous_coverage')):
                    if row[flag]:
                        assert row['methods'][method]['net_gain'] >= row['methods'][method]['lower'] - 1e-12
                        assert not row['methods'][method]['harmful']


def test_same_target_proxy_difference_matches_closed_form():
    groups, n, sigma = 4, 15, .5
    budget = 2*groups*n
    rows = pilot.radius_diagnostics(groups, n, .05, sigma)
    for row in rows:
        k = row['changed_groups']
        assert row['proxy_difference'] == pytest.approx(sigma*sigma*(groups-1)*k*(k-1)/budget)
        assert row['unequal_radius'] <= row['uniform_radius'] + 1e-14
    assert rows[0]['proxy_difference'] == pytest.approx(0.)
    assert all(row['proxy_difference'] > 0 for row in rows[1:])


def test_freeze_is_immutable_and_run_cannot_be_repeated(tmp_path, monkeypatch):
    config = small_config()
    monkeypatch.setattr(pilot, 'ROOT', tmp_path)
    config_path = tmp_path/'input.json'
    config_path.write_text(json.dumps(config))
    folder = tmp_path/'experiments'/'pilot'
    pilot.create_freeze(config_path, folder)
    assert not (folder/'results.json').exists()
    result = pilot.run_frozen(folder)
    assert len(result['cells']) == 24
    with pytest.raises(FileExistsError):
        pilot.run_frozen(folder)
    (folder/'protocol.json').write_text('{}')
    with pytest.raises(ValueError, match='frozen source differs'):
        pilot.validate_freeze(folder)


def test_protocol_rejects_repeated_seed_and_unequal_budget():
    config = small_config()
    changed = deepcopy(config)
    changed['bootstrap_seed'] = changed['assessment_seed']
    with pytest.raises(ValueError, match='seed'):
        pilot.validate_config(changed)
    changed = deepcopy(config)
    changed['settings'][0]['star_samples_per_edit'][0] = 1
    with pytest.raises(ValueError, match='budget'):
        pilot.validate_config(changed)

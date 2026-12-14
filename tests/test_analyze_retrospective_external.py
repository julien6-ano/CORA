import json
from pathlib import Path

import numpy as np
import pytest

from cora.reconfiguration.retrospective_baselines import evaluate_selection
from scripts import analyze_retrospective_external as analysis


def test_family_is_fixed_and_incomplete_cohorts_have_no_interval():
    assert len(analysis.FAMILY) == 24
    expected = {key: set(range(20)) for key in analysis.FAMILY}
    first = analysis.FAMILY[0]
    records = []
    for i in range(19):
        records.append({'family': first, 'seed': i, 'baseline': 0, 'cora': 0,
            'baseline_untested': False, 'cora_untested': False, 'status_quo_unsampled': True,
            'selector': {'status': 'failed' if i == 0 else 'ok', 'selected_index': 0,
                         'exception_type': 'ValueError' if i == 0 else None,
                         'queries': [], 'wall_seconds': .1, 'cpu_seconds': .1},
            'evaluation': {'cora_minus_baseline_regret': float(i) / 10,
                           'paired_reference_radius': 0., 'cora_regret': 0.,
                           'selected_regret': 0., 'selected_gain': 0.}})
    groups = analysis.summarize(expected, records, repetitions=1000)
    assert len(groups) == 24
    assert groups[0]['missing_scene_seeds'] == [19]
    assert groups[0]['failures'] == 1
    assert groups[0]['failure_reasons'] == {'ValueError': 1}
    assert groups[0]['comparison']['paired_interval']['interval_status'] == 'withheld_incomplete_cohort'
    assert groups[0]['comparison']['baseline_untested_selection_count_excluding_status_quo'] == 0
    assert groups[0]['comparison']['baseline_status_quo_not_sampled_count'] == 19
    assert groups[1]['recorded_scenes'] == 0 and groups[1]['comparison'] is None


def test_complete_group_uses_full_family_and_propagates_reference_uncertainty():
    expected = {key: set(range(20)) for key in analysis.FAMILY}
    first = analysis.FAMILY[0]
    records = [{'family': first, 'seed': i, 'baseline': 0, 'cora': 1,
                'baseline_untested': True, 'cora_untested': True, 'status_quo_unsampled': False,
                'selector': {'status': 'ok', 'selected_index': 1, 'queries': [{'index': 0}],
                             'wall_seconds': 0., 'cpu_seconds': 0.},
                'evaluation': {'cora_minus_baseline_regret': -.5 - i / 100,
                               'paired_reference_radius': .1, 'cora_regret': 1.,
                               'selected_regret': 2., 'selected_gain': .2}}
               for i in range(20)]
    result = analysis.summarize(expected, records, repetitions=1000)[0]
    assert result['complete_cohort']
    interval = result['comparison']['paired_interval']
    assert interval['family_size'] == 24
    assert interval['alpha_reference_external'] == .01
    assert interval['mean_bounds'][0] == pytest.approx(-.695)
    assert interval['mean_bounds'][1] == pytest.approx(-.495)
    assert result['comparison']['baseline_untested_selection_count_excluding_status_quo'] == 20
    assert result['comparison']['baseline_status_quo_not_sampled_count'] == 0


def test_selector_rejects_bad_query_and_failed_non_fallback():
    base = {'status': 'ok', 'budget': 2, 'selected_index': 1, 'certificate': False,
            'queries': [{'index': 1, 'step': 0, 'value': 3.}], 'wall_seconds': 0., 'cpu_seconds': 0.}
    assert analysis._validate_selector(base, baseline=0, targets={0, 1, 2}, accessible={0, 1},
                                       budget=2, observer=lambda i, step: 3.) == 1
    bad = {**base, 'queries': [{'index': 2, 'step': 0, 'value': 3.}]}
    with pytest.raises(ValueError, match='access'):
        analysis._validate_selector(bad, baseline=0, targets={0, 1, 2}, accessible={0, 1},
                                    budget=2, observer=lambda i, step: 3.)
    bad = {**base, 'status': 'failed'}
    with pytest.raises(ValueError, match='fall back'):
        analysis._validate_selector(bad, baseline=0, targets={0, 1, 2}, accessible={0, 1},
                                    budget=2, observer=lambda i, step: 3.)


def test_jaxnav_source_and_decision_scoring_are_rechecked(tmp_path):
    family = ('jaxnav', 'isolated', 'restricted', 12, 'q_learning')
    expected = {family: {1}}
    scene = {'domain': 'jaxnav', 'features': [[1.], [1.]], 'costs': [0., .1],
             'baseline': 0, 'accessible': [0, 1], 'targets': [0, 1], 'experiments': [0],
             'reference_means': [0., 1.], 'metadata': {'reference_radii': [0., 0.]}}
    view = {'scene': scene, 'cora_selected': 0, 'unit': {'sha256': 'sourcehash', 'path': str(tmp_path / 'old')}}
    selector = {'status': 'ok', 'budget': 12, 'selected_index': 1, 'certificate': False,
                'queries': [{'index': 1, 'step': 0, 'value': 1.}], 'wall_seconds': 0., 'cpu_seconds': 0.}
    row = {'domain': 'jaxnav', 'context': 'isolated', 'access': 'restricted', 'historical_budget': 12,
           'method': 'q_learning', 'scene_seed': 1, 'cora_selected': 0, 'scene_sha256': 'sourcehash',
           'source_path': str(tmp_path / 'old'), 'selector': selector,
           'evaluation': evaluate_selection(scene, 1, 0)}
    path = tmp_path / 'results.json'
    code = 'src/cora/reconfiguration/retrospective_baselines.py'
    source = {'source_code_sha256': {code: analysis._hash(analysis.ROOT / code)}}
    path.write_text(json.dumps({'format': 'cora-retrospective-external-jaxnav-results-v1',
                                'source': source, 'records': [row]}))
    result = analysis._jaxnav_records(path, {('isolated', 1, 'restricted', 12): view}, expected)
    assert not result[0]['baseline_untested'] and result[0]['status_quo_unsampled']
    row['cora_selected'] = 1
    path.write_text(json.dumps({'format': 'cora-retrospective-external-jaxnav-results-v1',
                                'source': source, 'records': [row]}))
    with pytest.raises(ValueError, match='CORA choice'):
        analysis._jaxnav_records(path, {('isolated', 1, 'restricted', 12): view}, expected)


def test_brasier_unit_hash_and_reference_radius_are_verified(tmp_path, monkeypatch):
    directory = tmp_path / 'new-results'
    units = directory / 'units'
    units.mkdir(parents=True)
    bank_path = tmp_path / 'bank.npz'
    reference = np.full((36, 4096), .4)
    observed = np.full((11, 2816), .4)
    accessible = [14, 0, 1, 2, 3, 4, 5, 6, 18, 24, 30]
    np.savez_compressed(bank_path, observations_indices=np.array(accessible),
                        observations_normalized_return=observed, reference_indices=np.arange(36),
                        reference_normalized_return=reference)
    source_manifest = tmp_path / 'source-manifest.json'
    source_manifest.write_text('{}')
    scene = {'baseline': 14, 'accessible': accessible, 'targets': list(range(36)),
             'experiments': accessible, 'costs': [0.] * 36}
    cohort = {'protocol_sha256': 'p', 'original_results_sha256': 'o', 'recovery_sha256': 'r',
              'original_rows': {('forecast_day', 1): {'views': {'all_36': {'methods': {
                  'conditioned': {'selected_index': 14, 'regret_reference_point': 0.}}}}}}}
    monkeypatch.setattr(analysis, '_unit_inputs', lambda *args: (scene, 14, bank_path, source_manifest))
    selector = {'method': 'q_learning', 'status': 'ok', 'budget': 2816, 'selected_index': 14,
                'certificate': False, 'queries': [{'index': 0, 'step': 0, 'value': .4}],
                'wall_seconds': 0., 'cpu_seconds': 0., 'evaluation': {
                    'selected_gain': 0., 'selected_regret': 0., 'cora_gain': 0., 'cora_regret': 0.,
                    'cora_minus_baseline_regret': 0., 'paired_reference_radius': 0.}}
    unit = {'format': 'cora-retrospective-brasier-external-unit-v1', 'context': 'forecast_day',
            'scene_seed': 1, 'original_cora_selected_index': 14, 'equal_decision_budget': True,
            'original_decision_budget': 2816, 'new_decision_budget': 2816,
            'source_manifest_sha256': analysis._hash(source_manifest),
            'decision_and_reference_bank_sha256': analysis._hash(bank_path),
            'original_results_sha256': 'o', 'recovery_sha256': 'r', 'protocol_sha256': 'p',
            'records': [selector]}
    unit_path = units / 'forecast_day-1.json'
    unit_path.write_text(json.dumps(unit))
    manifest = {'format': 'cora-retrospective-brasier-external-campaign-v1', 'protocol_sha256': 'p',
                'original_results_sha256': 'o', 'recovery_sha256': 'r', 'methods': ['q_learning'],
                'results': [{'context': 'forecast_day', 'seed': 1, 'status': 'ok',
                             'path': str(unit_path), 'sha256': analysis._hash(unit_path)}]}
    (directory / 'manifest.json').write_text(json.dumps(manifest))
    expected = {('brasier', 'forecast_day', 'restricted_11_tests_36_targets', 2816, 'q_learning'): {1}}
    records, _ = analysis._brasier_records(directory, cohort, expected)
    assert records[0]['status_quo_unsampled'] and not records[0]['baseline_untested']
    unit_path.write_text('{}')
    with pytest.raises(ValueError, match='hash'):
        analysis._brasier_records(directory, cohort, expected)

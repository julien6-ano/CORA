import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.analyze_retrospective_baselines import analyze, main


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + '\n')
    return path


def selector(status='ok', selected=0, budget=2):
    return {'status': status, 'selected_index': selected, 'budget': budget,
            'queries': [{'index': 0, 'step': 0, 'value': .2}],
            'exception_type': 'RuntimeError' if status == 'failed' else None,
            'message': 'intentional failure' if status == 'failed' else None,
            'wall_seconds': .1, 'cpu_seconds': .05, 'certificate': False,
            'decision': None if status == 'failed' else {'selected_index': selected}}


@pytest.fixture
def campaign(tmp_path):
    root = tmp_path / 'shard'
    results = []
    records = []
    artifacts = {}
    for domain, context, seed in [('jaxnav', 'isolated', 7), ('jaxnav', 'isolated', 9),
                                  ('brasier', 'forecast_day', 11)]:
        path = root / domain / context / str(seed) / 'restricted' / 'scene.json'
        scene = {'format': 'cora-prospective-scene-v1', 'domain': domain, 'context': context,
                 'scene_seed': seed, 'baseline': 0, 'costs': [0., .1], 'targets': [0, 1],
                 'accessible': [0, 1], 'experiments': [0, 1], 'reference_means': [.2, .7],
                 'seeds': {'development': [], 'calibration': [], 'observations': [10, 11],
                           'reference': [12, 13] if domain == 'brasier' else []},
                 'metadata': {'access': 'restricted', 'prefix': 2, 'budget': 2,
                              'reference_radii': [0., 0.]}}
        if domain == 'brasier':
            path.parent.mkdir(parents=True, exist_ok=True)
            bank = path.parent / 'raw_banks.npz'
            np.savez_compressed(bank, reference_indices=[0, 1],
                                reference_normalized_return=[[.1, .3], [.6, .8]])
            scene['metadata']['raw_banks_sha256'] = digest(bank)
            artifacts[str(bank.relative_to(root))] = digest(bank)
        write(path, scene)
        artifacts[str(path.relative_to(root))] = digest(path)
        ev = {'domain': domain, 'context': context, 'access': 'restricted', 'scene_seed': seed,
              'C1': {'target_count': 2}, 'methods': {'cora': 1}}
        results.append({'selection': {'methods': {'cora': 1}}, 'evaluation': ev})
        if domain == 'jaxnav':
            records.append({'domain': domain, 'context': context, 'access': 'restricted', 'scene_seed': seed,
                            'method': 'q_learning', 'cora_selected': 1, 'source_path': str(path),
                            'scene_sha256': digest(path),
                            'selector': selector('failed' if seed == 9 else 'ok')})
        else:
            unit = {'format': 'cora-retrospective-brasier-unit-v1', 'domain': domain, 'context': context,
                    'access': 'restricted', 'scene_seed': seed, 'run_seed': 100,
                    'equal_decision_budget': True, 'original_decision_budget': 2, 'new_decision_budget': 2,
                    'original_cora_selected_index': 1,
                    'provenance': {'scene_path': str(path), 'scene_sha256': digest(path)},
                    'records': [{'method': 'q_learning', **selector()},
                                {'method': 'ppo', **selector(selected=1)}]}
            bra_path = write(tmp_path / 'brasier-unit.json', unit)
    shard_manifest = write(root / 'manifest.json', {'status': 'complete', 'artifacts_sha256': artifacts})
    merged = tmp_path / 'merged'
    original = write(merged / 'results.json', results)
    manifest = write(merged / 'manifest.json', {
        'format': 'cora-prospective-merged-v1', 'status': 'complete', 'results_count': len(results),
        'artifact_sha256': {'results.json': digest(original)},
        'shards': [{'path': str(root), 'manifest_sha256': digest(shard_manifest)}],
    })
    record_path = write(tmp_path / 'jaxnav-results.json',
                        {'format': 'cora-retrospective-baseline-results-v1', 'records': records})
    family = write(tmp_path / 'family.json', {'format': 'cora-retrospective-family-v1', 'comparisons': [
        {'domain': 'jaxnav', 'context': 'isolated', 'access': 'restricted', 'method': 'q_learning'},
        {'domain': 'brasier', 'context': 'forecast_day', 'access': 'restricted', 'method': 'q_learning'},
        {'domain': 'brasier', 'context': 'forecast_day', 'access': 'restricted', 'method': 'ppo'},
    ]})
    return {'results': original, 'manifest': manifest, 'family': family, 'jax': record_path, 'brasier': bra_path}


def run(campaign, records=None):
    return analyze(records or [campaign['jax'], campaign['brasier']], campaign['results'],
                   campaign['manifest'], campaign['family'], repetitions=1000)


def test_matched_cohorts_include_failures_and_allocate_reference_across_full_family(campaign):
    result = run(campaign)
    assert result['family_size'] == 3
    assert result['reference_means_in_full_family'] == 2  # two targets, shared by two methods
    assert result['reference_alpha_per_mean'] == pytest.approx(.005)
    jax, bra, ppo = result['comparisons']
    assert jax['complete_cohort'] and jax['recorded_scenes'] == 2
    assert jax['failures'] == 1 and jax['failure_reasons'] == {'RuntimeError': 1}
    assert jax['comparison']['mean_cora_minus_baseline_regret_reference_estimate'] == pytest.approx(-.4)
    assert jax['comparison']['methods']['baseline']['status_quo_count'] == 2
    assert bra['comparison']['paired_interval']['mean_bounds'][0] < -.4
    assert bra['comparison']['paired_interval']['mean_bounds'][1] > -.4
    assert ppo['comparison']['paired_interval']['mean_bounds'] == [0., 0.]
    assert all(row['comparison']['paired_interval']['interval_status'] == 'insufficient_scenes'
               for row in result['comparisons'])
    assert 'post-hoc' in result['scope']


def test_missing_cohort_is_explicit_and_never_treated_as_complete(campaign):
    payload = json.loads(campaign['jax'].read_text())
    payload['records'].pop()
    campaign['jax'].write_text(json.dumps(payload))
    result = run(campaign)
    jax = result['comparisons'][0]
    assert not jax['complete_cohort'] and jax['missing_scene_seeds'] == [9]
    assert jax['comparison']['paired_interval']['scene_bootstrap_interval'] is None
    assert jax['comparison']['paired_interval']['interval_status'] == 'withheld_incomplete_cohort'


def test_rejects_duplicate_wrong_cora_and_tampered_archived_source(campaign):
    payload = json.loads(campaign['jax'].read_text())
    payload['records'].append(payload['records'][0])
    campaign['jax'].write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='duplicate'):
        run(campaign)
    payload['records'].pop()
    payload['records'][0]['cora_selected'] = 0
    campaign['jax'].write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='archived CORA'):
        run(campaign)
    payload['records'][0]['cora_selected'] = 1
    campaign['jax'].write_text(json.dumps(payload))
    path = Path(payload['records'][0]['source_path'])
    path.write_text(path.read_text() + ' ')
    with pytest.raises(ValueError, match='Scene hash'):
        run(campaign)


def test_rejects_lower_budget_pilot_and_unpermitted_query(campaign):
    unit = json.loads(campaign['brasier'].read_text())
    unit['equal_decision_budget'] = False
    unit['new_decision_budget'] = 1
    campaign['brasier'].write_text(json.dumps(unit))
    with pytest.raises(ValueError, match='smaller budget'):
        run(campaign)
    unit['equal_decision_budget'] = True
    unit['new_decision_budget'] = 2
    unit['records'][0]['queries'][0]['index'] = 999
    campaign['brasier'].write_text(json.dumps(unit))
    with pytest.raises(ValueError, match='order, access'):
        run(campaign)


def test_cli_writes_new_output_and_will_not_overwrite(campaign, tmp_path):
    output = tmp_path / 'analysis.json'
    args = ['--records', str(campaign['jax']), str(campaign['brasier']),
            '--results', str(campaign['results']), '--manifest', str(campaign['manifest']),
            '--family', str(campaign['family']), '--output', str(output), '--repetitions', '1000']
    main(args)
    assert json.loads(output.read_text())['family_size'] == 3
    with pytest.raises(FileExistsError):
        main(args)


def test_unsampled_status_quo_is_not_an_untested_alternative(campaign):
    payload = json.loads(campaign['jax'].read_text())
    for record in payload['records']:
        record['selector']['queries'][0]['index'] = 1
    campaign['jax'].write_text(json.dumps(payload))
    result = run(campaign)
    jax = result['comparisons'][0]['comparison']
    assert jax['methods']['baseline']['status_quo_count'] == 2
    assert jax['methods']['baseline']['untested_selection_count'] == 0

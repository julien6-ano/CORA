import hashlib
import json
from pathlib import Path
import sys

import pytest

from scripts import run_retrospective_jaxnav as driver


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + '\n')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive(tmp_path):
    """One independent scene under both access rules, with sealed provenance."""
    config = {'format': 'cora-prospective-campaign-v1', 'stage': 'final',
              'scene_seeds': [42], 'access': ['full', 'restricted'],
              'jaxnav': {'contexts': ['isolated'], 'prefix': 2}}
    config_path = tmp_path / 'final.json'
    config_hash = write_json(config_path, config)
    shard = tmp_path / 'shard'
    merged = tmp_path / 'merged'
    hashes, results = {}, []
    for access in config['access']:
        scene = {'format': 'cora-prospective-scene-v1', 'domain': 'jaxnav',
                 'context': 'isolated', 'scene_seed': 42,
                 'features': [[1., 0.], [1., 1.], [1., 2.]],
                 'costs': [0., .1, .2], 'baseline': 0,
                 'accessible': [0, 1, 2] if access == 'full' else [0, 1],
                 'targets': [0, 1, 2], 'experiments': [0, 1],
                 'reference_means': [0., .5, 1.],
                 'metadata': {'prefix': 2, 'access': access, 'stage': 'final',
                              'reference_radii': [0., 0., 0.], 'reference_kind': 'deterministic'}}
        result = {'selection': {'methods': {'cora': 1}, 'adoption_authorized': False},
                  'evaluation': {'domain': 'jaxnav', 'context': 'isolated', 'scene_seed': 42,
                                 'access': access, 'C3': {'cora': {'selected': 1,
                                 'gain_reference_point': .4, 'regret_reference_point': .4}}}}
        for name, obj in [('scene.json', scene), ('result.json', result)]:
            rel = f'jaxnav/isolated/42/{access}/{name}'
            hashes[rel] = write_json(shard / rel, obj)
        results.append(result)
    shard_manifest = {'status': 'complete', 'config_sha256': config_hash,
                      'shard': {'index': 0}, 'artifacts_sha256': hashes}
    shard_hash = write_json(shard / 'manifest.json', shard_manifest)
    result_hash = write_json(merged / 'results.json', results)
    manifest = {'status': 'complete', 'config_sha256': config_hash, 'config': config,
                'artifact_sha256': {'results.json': result_hash},
                'shards': [{'index': 0, 'path': str(shard), 'manifest_sha256': shard_hash}]}
    write_json(merged / 'manifest.json', manifest)
    return merged, config_path, shard


def test_replay_preserves_cora_and_applies_declared_budget(tmp_path):
    merged, config, shard = archive(tmp_path)
    output = driver.replay(merged, config)
    assert output['scope'].startswith('post-hoc')
    assert not output['source']['original_cora_recomputed']
    assert len(output['records']) == 6
    for record in output['records']:
        assert record['scene_seed'] == 42 and record['cora_selected'] == 1
        assert not record['cora_adoption_authorized']
        assert record['evaluation']['cora_regret'] == pytest.approx(.4)
        assert record['selector']['status'] == 'ok'
        assert record['selector']['budget'] == len(record['selector']['queries']) == 2
        assert all(q['index'] in ([0, 1, 2] if record['access'] == 'full' else [0, 1])
                   for q in record['selector']['queries'])
        assert Path(record['source_path']).is_relative_to(shard)


def test_altered_historical_scene_fails_before_replay(tmp_path):
    merged, config, shard = archive(tmp_path)
    path = shard / 'jaxnav/isolated/42/full/scene.json'
    scene = json.loads(path.read_text())
    scene['reference_means'][2] = 999.
    write_json(path, scene)
    with pytest.raises(ValueError, match='modified sealed artifact'):
        driver.replay(merged, config)


def test_protected_archives_cannot_be_used_as_output(tmp_path, monkeypatch):
    merged, config, shard = archive(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['run_retrospective_jaxnav.py', '--merged-dir', str(merged),
                                    '--config', str(config), '--output', str(shard / 'new.json')])
    with pytest.raises(ValueError, match='archived input'):
        driver.main()
    assert not (shard / 'new.json').exists()


def test_unauthorized_query_is_recorded_as_failure(tmp_path, monkeypatch):
    merged, config, _ = archive(tmp_path)

    def bad_runner(name, public, observe, budgets, seed, config):
        assert not hasattr(public, 'reference_means')
        # Index 2 is unavailable in the restricted view.
        observe(2, 0)
        return [{'selected_index': 2, 'budget': budgets[0]}], []

    monkeypatch.setattr(driver, 'run_organization_rl', bad_runner)
    output = driver.replay(merged, config)
    failed = [r for r in output['records'] if r['access'] == 'restricted' and r['method'] != 'conservative_linear']
    assert len(failed) == 2
    assert all(r['selector']['status'] == 'failed' and r['selector']['selected_index'] == 0 for r in failed)
    assert all('not experimentally accessible' in r['selector']['message'] for r in failed)

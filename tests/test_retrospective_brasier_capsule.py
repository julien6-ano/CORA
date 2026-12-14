import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
import pytest

from scripts.analyze_retrospective_baselines import analyze
from scripts.prepare_retrospective_brasier_capsule import prepare
from scripts.retrospective_brasier_capsule_worker import execute, run_packed_unit, verify_capsule


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + '\n')
    return path


def archive(tmp_path):
    root = tmp_path / 'old-shard'
    folder = root / 'brasier' / 'forecast_day' / '123' / 'restricted'
    folder.mkdir(parents=True)
    bank = folder / 'raw_banks.npz'
    np.savez_compressed(bank, reference_indices=[0, 1, 2],
                        reference_normalized_return=[[.1, .3], [.6, .8], [.8, 1.]])
    scene = {'format': 'cora-prospective-scene-v1', 'domain': 'brasier', 'context': 'forecast_day',
             'scene_seed': 123, 'states': [[0, 0], [1, 0], [2, 0]],
             'features': [[1., 0.], [1., 1.], [1., 2.]], 'costs': [0., .1, .2],
             'baseline': 0, 'accessible': [0, 1], 'targets': [0, 1, 2], 'experiments': [0, 1],
             'means': [.2, .7], 'radii': [.1, .1], 'reference_means': [.2, .7, .9],
             'seeds': {'development': [], 'calibration': [1], 'observations': [2], 'reference': [3, 4]},
             'metadata': {'access': 'restricted', 'horizon': 120, 'gamma': 1., 'edit_cost_raw': .25,
                          'budget': 4, 'observation_counts': [2, 2], 'return_range': [0., 1.],
                          'reference_radii': [.1, .1, .1], 'raw_banks_sha256': digest(bank)}}
    source_scene = write(folder / 'scene.json', scene)
    evaluation = {'domain': 'brasier', 'context': 'forecast_day', 'scene_seed': 123, 'access': 'restricted',
                  'budget': 4, 'methods': {'cora': 1}, 'C1': {'target_count': 3}, 'C3': {'cora': {'selected': 1}}}
    result = {'selection': {'methods': {'cora': 1}}, 'evaluation': evaluation}
    source_result = write(folder / 'result.json', result)
    config = {'format': 'cora-prospective-campaign-v1', 'stage': 'final', 'scene_seeds': [123],
              'access': ['restricted'], 'brasier': {'contexts': ['forecast_day'], 'experiment_count': 2,
                                                   'observation_repetitions': 2}}
    config_path = write(tmp_path / 'config.json', config)
    shard_manifest = write(root / 'manifest.json', {
        'status': 'complete', 'config_sha256': digest(config_path), 'artifacts_sha256': {
            str(p.relative_to(root)): digest(p) for p in (bank, source_scene, source_result)}})
    merged = tmp_path / 'merged'
    merged_results = write(merged / 'results.json', [result])
    write(merged / 'manifest.json', {
        'format': 'cora-prospective-merged-v1', 'status': 'complete', 'config': config,
        'config_sha256': digest(config_path), 'results_count': 1,
        'shards': [{'path': str(root), 'manifest_sha256': digest(shard_manifest)}],
        'artifact_sha256': {'results.json': digest(merged_results)}})
    return {'merged': merged, 'config': config_path, 'scene': source_scene, 'bank': bank}


def unpack(snapshot, root):
    root.mkdir()
    with tarfile.open(snapshot, 'r:gz') as archive:
        archive.extractall(root, filter='data')


def test_capsule_is_portable_redacted_and_validates_snapshot(tmp_path):
    old = archive(tmp_path)
    original_hash = digest(old['scene'])
    prepared = prepare(old['merged'], old['config'], tmp_path / 'capsule', shards=1, run_seed=9)
    capsule = json.loads(Path(prepared['capsule']).read_text())
    packed = capsule['units'][0]
    assert packed['original_cora_selected_index'] == 1
    assert packed['original_decision_budget'] == 4
    assert packed['provenance']['scene_sha256'] == original_hash
    assert all(name not in packed['scene'] for name in ('reference_means', 'means', 'radii'))
    assert 'reference_radii' not in packed['scene']['metadata']
    assert digest(old['scene']) == original_hash
    assert capsule['planning_estimate']['pilot_episodes_one_method'] == 32
    assert 'do not run on the front-end' in Path(prepared['commands']).read_text()
    snapshot_root = tmp_path / 'extracted'
    unpack(prepared['snapshot'], snapshot_root)
    assert verify_capsule(prepared['capsule'], prepared['capsule_sha256'], prepared['snapshot'],
                          source_root=snapshot_root) == capsule
    with pytest.raises(ValueError, match='Capsule SHA'):
        verify_capsule(prepared['capsule'], '0' * 64, prepared['snapshot'], source_root=snapshot_root)
    (snapshot_root / 'src/cora/__init__.py').write_text('tampered')
    with pytest.raises(ValueError, match='source hash'):
        verify_capsule(prepared['capsule'], prepared['capsule_sha256'], prepared['snapshot'], source_root=snapshot_root)


def test_offline_worker_output_is_analyzer_compatible_and_does_not_read_reference(tmp_path):
    old = archive(tmp_path)
    prepared = prepare(old['merged'], old['config'], tmp_path / 'capsule', shards=1, run_seed=9)
    capsule = json.loads(Path(prepared['capsule']).read_text())
    def observer_factory(scene, seed, budget):
        assert 'reference_means' not in scene and budget == 4 and seed == 9
        return lambda index, step: .2 + .3 * index
    def mock_unit(unit, *, run_seed):
        return run_packed_unit(unit, run_seed=run_seed, observer_factory=observer_factory)
    control = execute(capsule, prepared['capsule_sha256'], 0, tmp_path / 'worker-output', unit_runner=mock_unit)
    assert control['status'] == 'complete' and len(control['units']) == 1
    unit_path = tmp_path / 'worker-output/shard-0000' / control['units'][0]['file']
    unit = json.loads(unit_path.read_text())
    assert unit['equal_decision_budget'] and unit['original_cora_selected_index'] == 1
    assert len(unit['records']) == 3 and all(record['status'] == 'ok' for record in unit['records'])
    assert unit['provenance']['scene_path'] == str(old['scene'].resolve())
    family = write(tmp_path / 'family.json', {'format': 'cora-retrospective-family-v1', 'comparisons': [
        {'domain': 'brasier', 'context': 'forecast_day', 'access': 'restricted', 'method': method}
        for method in ('q_learning', 'ppo', 'conservative_linear')]})
    report = analyze(unit_path, old['merged'] / 'results.json', old['merged'] / 'manifest.json', family,
                     repetitions=1000)
    assert report['reference_means_in_full_family'] == 3
    assert all(c['recorded_scenes'] == 1 and c['complete_cohort'] for c in report['comparisons'])
    with pytest.raises(FileExistsError):
        execute(capsule, prepared['capsule_sha256'], 0, tmp_path / 'worker-output', unit_runner=mock_unit)


def test_archived_tampering_is_rejected_before_capsule_creation(tmp_path):
    old = archive(tmp_path)
    old['bank'].write_bytes(b'tampered')
    output = tmp_path / 'capsule'
    with pytest.raises(ValueError, match='bank hash'):
        prepare(old['merged'], old['config'], output, shards=1)
    assert not output.exists()


def test_initialization_failure_is_preserved_and_uses_status_quo(tmp_path):
    old = archive(tmp_path)
    prepared = prepare(old['merged'], old['config'], tmp_path / 'capsule', shards=1)
    capsule = json.loads(Path(prepared['capsule']).read_text())
    def broken(scene, seed, budget):
        raise RuntimeError('simulator unavailable')
    def mock_unit(unit, *, run_seed):
        return run_packed_unit(unit, run_seed=run_seed, observer_factory=broken)
    control = execute(capsule, prepared['capsule_sha256'], 0, tmp_path / 'worker-output', unit_runner=mock_unit)
    assert control['status'] == 'failed'
    unit = json.loads((tmp_path / 'worker-output/shard-0000' / control['units'][0]['file']).read_text())
    assert all(r['status'] == 'failed' and r['selected_index'] == 0 for r in unit['records'])
    assert all(r['exception_type'] == 'RuntimeError' for r in unit['records'])

import json
from pathlib import Path
import sys

import pytest

from scripts.run_retrospective_brasier import load_archived_unit, main, run_unit, sha256


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def archived_unit(tmp_path):
    root = tmp_path / 'shard'
    scene_dir = root / 'brasier' / 'forecast_day' / '123' / 'restricted'
    scene_dir.mkdir(parents=True)
    bank_path = scene_dir / 'raw_banks.npz'
    bank_path.write_bytes(b'bank bytes used only for hash integrity')
    scene = {
        'format': 'cora-prospective-scene-v1',
        'domain': 'brasier', 'context': 'forecast_day', 'scene_seed': 123,
        'features': [[1., 0.], [1., 1.], [1., 2.]],
        'costs': [0., .1, .2], 'states': [[0, 0], [1, 0], [2, 0]],
        'baseline': 0, 'accessible': [0, 1], 'targets': [0, 1, 2],
        'experiments': [0, 1], 'reference_means': [0., 1., 1.5],
        'seeds': {'development': [], 'calibration': [1], 'observations': [2], 'reference': [3]},
        'metadata': {'access': 'restricted', 'budget': 4, 'observation_counts': [2, 2],
                     'reference_radii': [.1, .1, .1], 'raw_banks_sha256': sha256(bank_path)},
    }
    scene_path = scene_dir / 'scene.json'
    _write(scene_path, scene)
    shard = {'status': 'complete', 'config_sha256': 'confighash', 'artifacts_sha256': {
        scene_path.relative_to(root).as_posix(): sha256(scene_path),
        bank_path.relative_to(root).as_posix(): sha256(bank_path)}}
    shard_manifest = root / 'manifest.json'
    _write(shard_manifest, shard)
    merged = tmp_path / 'merged'
    result_path = merged / 'results.json'
    _write(result_path, [{'evaluation': {'domain': 'brasier', 'context': 'forecast_day',
        'scene_seed': 123, 'access': 'restricted'}, 'selection': {'methods': {'cora': 0}}}])
    manifest = {'status': 'complete', 'format': 'cora-prospective-merged-v1',
        'config_sha256': 'confighash', 'shards': [{'path': str(root),
        'manifest_sha256': sha256(shard_manifest)}],
        'artifact_sha256': {'results.json': sha256(result_path)}}
    _write(merged / 'manifest.json', manifest)
    return scene_path, merged


def test_runs_unchanged_cora_against_three_budgeted_selectors(tmp_path):
    scene_path, merged = archived_unit(tmp_path)
    before = sha256(scene_path), sha256(merged / 'results.json')
    def factory(scene, run_seed, budget):
        assert scene['scene_seed'] == 123 and budget == 4
        return lambda index, step: float(index)
    result = run_unit(scene_path, merged, run_seed=9, observer_factory=factory)
    assert result['original_cora_selected_index'] == 0
    assert result['equal_decision_budget'] and result['new_decision_budget'] == 4
    assert [r['method'] for r in result['records']] == ['q_learning', 'ppo', 'conservative_linear']
    for row in result['records']:
        assert row['status'] == 'ok'
        assert len(row['queries']) <= 4
        assert {q['index'] for q in row['queries']} <= {0, 1}
        assert row['selected_index'] in {0, 1, 2}
        assert row['evaluation']['cora_gain'] == 0.
    assert (sha256(scene_path), sha256(merged / 'results.json')) == before


def test_lower_budget_is_explicitly_a_pilot_not_equal_comparison(tmp_path):
    scene_path, merged = archived_unit(tmp_path)
    result = run_unit(scene_path, merged, run_seed=1, budget=2, methods=['q_learning'],
        observer_factory=lambda s, seed, budget: lambda index, step: 0.)
    assert not result['equal_decision_budget']
    assert result['original_decision_budget'] == 4
    assert result['new_decision_budget'] == 2


def test_tampering_with_archived_scene_or_results_is_rejected(tmp_path):
    scene_path, merged = archived_unit(tmp_path)
    data = json.loads(scene_path.read_text())
    data['reference_means'][0] = 100.
    _write(scene_path, data)
    with pytest.raises(ValueError, match='scene hash'):
        load_archived_unit(scene_path, merged)
    scene_path, merged = archived_unit(tmp_path / 'other')
    _write(merged / 'results.json', [])
    with pytest.raises(ValueError, match='CORA decisions'):
        load_archived_unit(scene_path, merged)


def test_output_cannot_be_placed_in_original_shard(tmp_path, monkeypatch):
    scene_path, merged = archived_unit(tmp_path)
    output = scene_path.parent / 'new-baseline.json'
    monkeypatch.setattr(sys, 'argv', ['run_retrospective_brasier.py', '--scene', str(scene_path),
                                    '--merged-dir', str(merged), '--run-seed', '1',
                                    '--output', str(output)])
    with pytest.raises(ValueError, match='archived input'):
        main()
    assert not output.exists()

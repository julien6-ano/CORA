import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import replay_brasier_predictable_affine as module


def test_compare_scene_uses_same_fixed_weights_and_declared_catalogue():
    catalogue = {'features': [[1., 0., 0.], [1., 0., 1.], [1., 1., 0.], [1., 1., 1.]],
                 'costs': [0., .1, .1, .2], 'baseline': 0, 'targets': [0, 1, 2, 3],
                 'experiments': [0, 1, 2]}
    manifest = {'baseline': 0, 'experiment_ids': [0, 1, 2]}
    data = np.full((3, 128), .5)
    result = module.compare_scene(catalogue, manifest, data, [0, 1, 2], .01)
    assert all(r['retains_status_quo'] and not r['adoption_authorized'] for r in result.values())
    with pytest.raises(ValueError, match='identities'):
        module.compare_scene(catalogue, manifest, data, [0, 2, 1], .01)
    catalogue['features'][0][0] = 0.
    with pytest.raises(ValueError, match='intercept'):
        module.compare_scene(catalogue, manifest, data, [0, 1, 2], .01)


def test_partial_replay_records_failure_instead_of_dropping_scene(tmp_path, monkeypatch):
    monkeypatch.setattr(module, 'SEEDS', {'forecast_day': [123]})
    monkeypatch.setattr(module, 'PREFIXES', (4096,))
    monkeypatch.setattr(module, 'audit', lambda root: {'verified_prefixes': [
        {'context': 'forecast_day', 'seed': 123, 'prefix': 4096}]})
    def fail(*args):
        raise ValueError('incompatible scene')
    monkeypatch.setattr(module, 'compare_scene', fail)
    folder = tmp_path / 'units' / '123'
    folder.mkdir(parents=True)
    (folder / 'manifest.json').write_text(json.dumps({'baseline': 0, 'experiment_ids': [0, 1]}))
    np.savez_compressed(folder / 'prefix-4096.npz', observations_indices=[0, 1],
                        observations_normalized_return=np.full((2, 4), .5))
    catalogs = {'seeds': {'forecast_day': [123]}, 'items': [{'context': 'forecast_day', 'scene_seed': 123}]}
    result = module.replay(tmp_path, catalogs)
    assert result['successes'] == 0 and result['failures'] == 1
    assert result['rows'][0]['status'] == 'failed' and 'incompatible scene' in result['rows'][0]['error']


def test_cli_refuses_archived_output(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['replay', '--archive-root', str(tmp_path),
                                     '--output', str(tmp_path / 'result.json')])
    with pytest.raises(ValueError, match='outside archived'):
        module.main()
    assert not (tmp_path / 'result.json').exists()

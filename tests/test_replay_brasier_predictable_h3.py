import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import replay_brasier_predictable_h3 as module


def test_compare_bank_covers_known_minimax_score_and_validates_catalogue():
    catalogue = {'features': [[1., 0., 0.], [1., 0., 1.], [1., 1., 0.], [1., 1., 1.]],
                 'baseline': 0}
    manifest = {'baseline': 0}
    means = np.array([.2, .4, .45, .8])
    data = np.repeat(means[:, None], 512, axis=1)
    score = abs(means[0] - means[1] - means[2] + means[3]) / 4
    result = module.compare_bank(catalogue, manifest, data, [0, 1, 2, 3], .05)
    for bound in result.values():
        assert bound['lower'] <= score <= bound['upper']
    with pytest.raises(ValueError, match='catalogue'):
        module.compare_bank(catalogue, manifest, data, [0, 2, 1, 3], .05)
    with pytest.raises(ValueError, match='catalogue'):
        module.compare_bank(catalogue, {'baseline': 1}, data, [0, 1, 2, 3], .05)


def test_failed_scene_is_preserved_instead_of_silently_excluded(tmp_path, monkeypatch):
    monkeypatch.setattr(module, 'SEEDS', {'forecast_day': [123]})
    monkeypatch.setattr(module, 'PREFIXES', (4096,))
    monkeypatch.setattr(module, 'audit', lambda root: {'verified_prefixes': [
        {'context': 'forecast_day', 'seed': 123, 'prefix': 4096}]})
    def fail(*args):
        raise ValueError('incompatible scene')
    monkeypatch.setattr(module, 'compare_bank', fail)
    folder = tmp_path / 'units' / '123'
    folder.mkdir(parents=True)
    (folder / 'manifest.json').write_text(json.dumps({'baseline': 0}))
    np.savez_compressed(folder / 'prefix-4096.npz', reference_indices=[0, 1],
                        reference_normalized_return=np.full((2, 4), .5))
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

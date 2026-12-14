import hashlib
import json

import numpy as np
import pytest

from analyze_brasier_pilot_h3 import per_scene_comparison, run


def test_comparison_support_and_known_additive_score():
    features = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]])
    values = np.repeat(np.array([.2, .4, .5, .8])[:, None], 512, axis=1)
    result = per_scene_comparison(features, values, 0, .001)
    true = abs(.2 - .4 - .5 + .8) / 4
    for bound in result.values():
        assert bound['lower'] <= true <= bound['upper']
        assert bound['upper'] <= .5 + bound['numerical_tolerance']
    values[0, 0] = 1.01
    with pytest.raises(ValueError, match='support'):
        per_scene_comparison(features, values, 0, .001)


def test_partial_pilot_and_integrity(tmp_path):
    unit = tmp_path / 'units' / '68751000'
    unit.mkdir(parents=True)
    manifest = {'context': 'forecast_day', 'scene_seed': 68751000,
                'prefixes': [256, 1024, 4096], 'baseline': 0}
    (unit / 'manifest.json').write_text(json.dumps(manifest))
    data = np.full((36, 256), .5)
    file = unit / 'prefix-256.npz'
    np.savez_compressed(file, reference_indices=np.arange(36), reference_normalized_return=data)
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    meta = unit / 'prefix-256.json'
    meta.write_text(json.dumps({'n': 256, 'array_sha256': digest}))
    plans = {'plans': {f'brasier/{c}/full': {} for c in ('forecast_day', 'open_season')}}
    provider = lambda context, seed, manifest, plan: np.ones((36, 1))
    out = run(tmp_path, {}, plans, feature_provider=provider)
    assert len(out['records']) == 1
    assert len(out['missing']) == 23
    assert out['records'][0]['per_method_delta'] == pytest.approx(.05 / 72)
    meta.write_text(json.dumps({'n': 256, 'array_sha256': 'wrong'}))
    with pytest.raises(ValueError, match='hash'):
        run(tmp_path, {}, plans, feature_provider=provider)


def test_detect_incorrect_reference_order(tmp_path):
    unit = tmp_path / 'units' / '68751000'
    unit.mkdir(parents=True)
    (unit / 'manifest.json').write_text(json.dumps({'context': 'forecast_day', 'scene_seed': 68751000,
                                                   'prefixes': [256, 1024, 4096], 'baseline': 0}))
    file = unit / 'prefix-256.npz'
    np.savez_compressed(file, reference_indices=np.arange(36)[::-1], reference_normalized_return=np.full((36, 256), .5))
    (unit / 'prefix-256.json').write_text(json.dumps({'n': 256, 'array_sha256': hashlib.sha256(file.read_bytes()).hexdigest()}))
    plans = {'plans': {f'brasier/{c}/full': {} for c in ('forecast_day', 'open_season')}}
    with pytest.raises(ValueError, match='reordered'):
        run(tmp_path, {}, plans, feature_provider=lambda *args: np.ones((36, 1)))

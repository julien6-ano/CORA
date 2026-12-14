"""The archive audit must reject corrupted decision boxes and protocol views."""
import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from cora.reconfiguration.physical import hoeffding_radius
from cora.reconfiguration.prospective_brasier import fixed_experiments


PATH = Path(__file__).resolve().parents[1] / 'scripts/analyze_brasier_common_boxes.py'
spec = importlib.util.spec_from_file_location('analyze_brasier_common_boxes', PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture():
    states = [[i, j] for i in range(6) for j in range(6)]
    x = [[1, *[int(i == u) for u in range(1, 6)],
             *[int(j == u) for u in range(1, 6)]] for i, j in states]
    e = fixed_experiments(x, 0, list(range(36)), 11)
    count, delta = 64, .05
    rho = hoeffding_radius(0., 1., count, delta/len(e))
    cfg = {'access': ['full', 'restricted'], 'brasier': {'contexts': ['forecast_day', 'open_season'],
        'experiment_count': 11, 'observation_repetitions': count, 'horizon': 120,
        'structural_bound': .1, 'delta': delta}}
    scene = {'domain': 'brasier', 'context': 'forecast_day', 'scene_seed': 1,
        'states': states, 'features': x, 'accessible': list(range(36)), 'baseline': 0,
        'experiments': e, 'means': [.5]*len(e), 'radii': [rho]*len(e),
        'targets': list(range(36)), 'costs': [0.]*36, 'structural_bound': .1,
        'metadata': {'access': 'full', 'delta_observation': delta, 'horizon': 120,
            'prefix': len(e), 'budget': len(e)*count, 'observation_counts': [count]*len(e),
            'return_range': [-2., 2.], 'value_transform': '(raw_return-low)/(high-low); no clipping; known affine transformation of objective and deployment costs'}}
    bank = {'observations_indices': np.array(e), 'observations_return': np.zeros((len(e), count)),
            'observations_normalized_return': np.full((len(e), count), .5)}
    result = {'evaluation': {'domain': 'brasier', 'context': 'forecast_day', 'scene_seed': 1,
                             'access': 'full', 'prefix': len(e), 'budget': len(e)*count},
              'selection': {'methods': {'cora': 0}, 'adoption_authorized': False,
                            'model_status': 'feasible'}}
    return scene, bank, result, cfg


def test_reconstructs_decision_box_from_only_observation_bank():
    scene, bank, result, cfg = fixture()
    report = module.audit_scene(scene, bank, result, cfg)
    assert report['constant_witness_exists'] and report['historical_cora_abstained']
    assert report['observation_episodes'] == 704
    assert not report['adoption_authorized']


@pytest.mark.parametrize('which', ['mean', 'radius', 'risk', 'access', 'bank', 'normalization', 'result', 'identity'])
def test_rejects_mismatched_archived_inputs(which):
    scene, bank, result, cfg = copy.deepcopy(fixture())
    if which == 'mean': scene['means'][0] += .01
    if which == 'radius': scene['radii'][0] += .01
    if which == 'risk': scene['metadata']['delta_observation'] = .04
    if which == 'access': scene['accessible'].remove(1)
    if which == 'bank': bank['observations_return'][0, 0] = 1.
    if which == 'normalization': scene['metadata']['return_range'] = [-1., 2.]
    if which == 'result': result['selection']['methods']['cora'] = 1
    if which == 'identity': result['evaluation']['scene_seed'] = 2
    with pytest.raises(ValueError):
        module.audit_scene(scene, bank, result, cfg)

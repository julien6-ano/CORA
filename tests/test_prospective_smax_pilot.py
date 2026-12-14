"""Focused checks on the independent SMAX pilot's information boundary."""
from copy import deepcopy
import importlib.util
from pathlib import Path

import numpy as np

from cora.constrained.features import BlockFeatures
from cora.reconfiguration.prospective import analyze_scene, compare_design_information

spec = importlib.util.spec_from_file_location('prospective_smax_pilot',
    Path(__file__).resolve().parents[1] / 'scripts/prospective_smax_pilot.py')
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


def scene():
    states = [[0,0],[0,1],[1,0],[1,1]]
    return {'format':'cora-prospective-scene-v1', 'domain':'smax', 'context':'stable',
            'scene_seed':42, 'states':states, 'features':BlockFeatures((2,2)).matrix(states).tolist(),
            'baseline':0, 'accessible':[0,1,2], 'targets':[0,1,2,3],
            'costs':[0.,.01,.01,.02], 'experiments':[0,1,2],
            'means':[.5,.6,.7], 'radii':[.1]*3, 'structural_bound':.1,
            'reference_means':[.4,.6,.5,.8],
            'assumptions':{f'H{i}':'test fixture' for i in range(1,6)},
            'seeds':{'development':[], 'calibration':[], 'observations':[], 'reference':[]},
            'metadata':{'access':'restricted', 'reference_radii':[.1]*4}}


def test_equal_budget_designs_are_public_and_change_identifiability():
    original = scene()
    snapshot = deepcopy(original)
    bank = np.arange(36, dtype=float).reshape(3,12)/100
    addition = pilot.observations_from_bank(original, [0,1,2], bank, [4,4,4])
    repetition = pilot.observations_from_bank(original, [0,1,2], bank, [6,6])
    assert original == snapshot
    assert addition['reference_means'] is None and repetition['reference_means'] is None
    assert addition['metadata']['budget'] == repetition['metadata']['budget'] == 12
    result = compare_design_information(addition, repetition)
    assert result['addition']['identifiable_fraction'] == 1.
    assert result['repetition']['identifiable_fraction'] == .5


def test_selector_does_not_change_with_private_reference():
    first = scene()
    second = deepcopy(first)
    second['reference_means'] = [1.9, 0., 0., 2.]
    assert analyze_scene(first)['selection'] == analyze_scene(second)['selection']


def test_access_views_are_distinct_fixed_designs_with_held_out_target():
    full = pilot.probes_for_access('full')
    restricted = pilot.probes_for_access('restricted')
    assert full == [0,1,3] and restricted == [0,1,2]
    assert set(full) - set(restricted) == {3}
    assert 3 not in scene()['accessible']
    base = scene()
    base['accessible'] = [0,1,2,3]
    full_scene = pilot.observations_from_bank(base, full, np.arange(36).reshape(3,12)/100, [4]*3)
    assert full_scene['experiments'] == full
    assert compare_design_information(full_scene,
        pilot.observations_from_bank(base, full, np.arange(36).reshape(3,12)/100, [6]*2)
    )['addition']['identifiable_fraction'] == 1.

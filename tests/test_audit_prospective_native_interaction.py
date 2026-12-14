import copy
import json
import os
import subprocess
import sys
import pytest

from scripts import audit_prospective_native_interaction as audit


@pytest.fixture(scope='module')
def archived_case():
    root = audit.ROOT / 'outputs/prospective_grid5000'
    rows = json.loads((audit.ANALYSIS/'results.json').read_text())
    row = next(r for r in rows if r['context'] == 'shared' and r['access'] == 'full'
               and r['eta_factor'] == .5 and r['cora']['selected_untested'])
    scene_path = next(root.glob('cora-prospective-final-20261205-s*/remote/output/jaxnav/'
                                f'shared/{row["scene_seed"]}/full/scene.json'))
    scene = json.loads(scene_path.read_text())
    view = {key: scene[key] for key in audit.SELECT_KEYS}
    view['structural_bound'] *= .5
    env = os.environ.copy()
    env.update(PYTHONPATH=str(audit.SNAPSHOT/'src'), OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    proc = subprocess.run([sys.executable, '-c', audit.REPLAY], input=json.dumps([view]),
                          text=True, capture_output=True, check=True, cwd=audit.ROOT, env=env)
    return scene, row, json.loads(proc.stdout)[0]


def test_archived_case_has_conditional_bounds_and_recorded_interaction(archived_case):
    scene, row, replay = archived_case
    result = audit.audit_case(scene, row, replay)
    assert result['target_was_accessible'] and not result['target_was_tested']
    assert result['h3_full_catalogue_exact_decimal_feasible']
    assert result['selected_lower'] > 0 and result['margin_over_tested_upper'] > 0
    assert result['reference_margin_over_tested'] >= result['margin_over_tested_upper'] - 1e-8
    assert result['interaction']['rectangles'] == 29
    assert result['interaction']['absolute_max'] > 1e-5


def test_held_out_reference_is_not_a_free_choice(archived_case):
    scene, row, replay = copy.deepcopy(archived_case)
    other = next(i for i in scene['targets'] if i not in scene['experiments']
                 and i != row['cora']['selected'])
    scene['reference_means'][other] += 100
    with pytest.raises(ValueError, match='incompatible'):
        audit.audit_case(scene, row, replay)


def test_probe_reference_disagreement_and_nonpositive_or_wrong_choice_rejected(archived_case):
    scene, row, replay = copy.deepcopy(archived_case)
    scene['reference_means'][scene['experiments'][0]] += 1
    with pytest.raises(ValueError, match='reference and decision probes'):
        audit.audit_case(scene, row, replay)
    scene, row, replay = copy.deepcopy(archived_case)
    replay['methods']['cora'] = scene['baseline']
    with pytest.raises(ValueError, match='untested proposal'):
        audit.audit_case(scene, row, replay)


def test_interaction_rectangles_not_just_any_value_difference():
    states = [[0, 0], [0, 1], [1, 0], [1, 1]]
    assert audit.interaction(states, [0, 2, 1, 3])['absolute_max'] == 0
    result = audit.interaction(states, [0, 2, 1, 3.5])
    assert result['rectangles'] == 1 and result['absolute_max'] == .5
    with pytest.raises(ValueError, match='no complete factorial rectangle'):
        audit.interaction(states[:3], [0, 1, 2])

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from scripts.build_jaxnav_design_review_capsule import project
from scripts.verify_jaxnav_design_review_capsule import verify


def test_projection_keeps_decision_inputs_and_discards_other_fields():
    view = {'experiments': [0, 1], 'scores': {'conditioned': {'selected': 1, 'secret': 12}},
            'selection': {'conditioned': 1, 'private': 7,
                          'intervals': [{'target': 1, 'lower': 0.1, 'upper': 0.2},
                                        {'target': 0, 'lower': None, 'upper': None}]}, 'unused': 'unused'}
    views = {a: {d: view for d in ('rank_repeat', 'breadth', 'decision')}
             for a in ('full', 'restricted')}
    ctx = {'reference': [1.0, 2.0], 'views': views, 'ignored': 'ignored'}
    out = project({42: {'isolated': ctx, 'shared': ctx}})
    assert out['kind'] == 'derived-numeric-projection'
    assert out['units']['42']['isolated']['views']['full']['decision'] == {
        'experiments': [0, 1], 'scores': {'conditioned': {'selected': 1}},
        'selection': {'conditioned': 1, 'intervals': {'1': [0.1, 0.2]}}}
    assert 'ignored' not in out['units']['42']['isolated']


def test_manifest_rejects_modified_and_extra_file(tmp_path):
    data = b'unchanged'
    (tmp_path/'data').write_bytes(data)
    (tmp_path/'SHA256SUMS').write_text(f'{hashlib.sha256(data).hexdigest()}  data\n')
    (tmp_path/'data').write_bytes(b'changed')
    with pytest.raises(ValueError, match='digest mismatch'):
        verify(tmp_path)
    (tmp_path/'data').write_bytes(data)
    (tmp_path/'extra').write_text('extra')
    with pytest.raises(ValueError, match='unexpected or missing'):
        verify(tmp_path)


def test_reviewer_capsule_checks_all_groups_and_selected_intervals(tmp_path):
    archive = Path('experiments/jaxnav_design_review_capsule_20261212_v4/jaxnav-design-review.zip')
    if not archive.exists():
        pytest.skip('local derived evidence is not present')
    with zipfile.ZipFile(archive) as z:
        z.extractall(tmp_path)
    result = verify(tmp_path)
    assert result['status'] == 'passed' and result['unit_count'] == 200
    assert len(result['groups']) == 12
    for ctx, expected in [('isolated', 78), ('shared', 0)]:
        group = result['structural_and_interval_checks'][f'{ctx}/restricted/decision']
        assert group['identifiable'] == 20
        assert group['untested_above_tested'] == expected
    assert result['groups']['isolated/restricted/decision']['paired']['best_observed']['cora_better'] == 78
    projection = tmp_path/'projected-units.json'
    raw = json.loads(projection.read_text())
    seed = next(iter(raw['units']))
    raw['units'][seed]['isolated']['reference'][0] += 1
    projection.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match='digest mismatch'):
        verify(tmp_path)
    sums = tmp_path/'SHA256SUMS'
    updated = hashlib.sha256(projection.read_bytes()).hexdigest()
    sums.write_text('\n'.join(f'{updated}  projected-units.json' if line.endswith('  projected-units.json') else line
                              for line in sums.read_text().splitlines()) + '\n')
    with pytest.raises(ValueError, match='reference'):
        verify(tmp_path)

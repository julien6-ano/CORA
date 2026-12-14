import copy
import json
from zipfile import ZipFile

import pytest

from scripts import package_jaxnav_point_shortcut_capsule as builder
from scripts import verify_jaxnav_point_shortcut_capsule as verifier


def make_root(root):
    for name in (*builder.INPUTS, 'scripts/verify_jaxnav_point_shortcut_capsule.py'):
        dest = root/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((builder.ROOT/name).read_bytes())
    return root


def test_rechecks_raw_timings_and_refuses_mismatched_results():
    report = json.loads((builder.ROOT/verifier.REPORT).read_text())
    assert set(verifier.check_report(report)) == {'isolated', 'shared'}
    changed = copy.deepcopy(report)
    changed['units'][0]['repetitions'][0]['max_absolute_bound_difference'] = .1
    with pytest.raises(ValueError, match='interval comparison'):
        verifier.check_report(changed)
    changed = copy.deepcopy(report)
    changed['fingerprints']['controlled_sources']['identified_set.py'] = '0'*64
    with pytest.raises(ValueError, match='fingerprints'):
        verifier.check_report(changed)
    changed = copy.deepcopy(report)
    changed['summary']['isolated']['median_full_seconds'] = 999.
    with pytest.raises(ValueError, match='Summary differs'):
        verifier.check_report(changed)


def test_build_extract_verify_and_reject_tampering(tmp_path):
    root = make_root(tmp_path/'source')
    dest = root/'experiments/capsule/point-shortcut.zip'
    assert builder.build(root, dest)['status'] == 'built'
    extracted = tmp_path/'extract'
    with ZipFile(dest) as archive:
        archive.extractall(extracted)
    checked = verifier.verify(extracted)
    assert checked['status'] == 'passed' and checked['synthetic_cases'] == 3
    path = extracted/verifier.SOURCE
    path.write_bytes(path.read_bytes()+b' ')
    with pytest.raises(ValueError, match='Changed capsule member'):
        verifier.verify(extracted)


def test_builder_rejects_modified_and_unsafe_input(tmp_path):
    root = make_root(tmp_path/'source')
    source = root/verifier.PARAGRAPH
    source.write_bytes(source.read_bytes()+b' ')
    with pytest.raises(ValueError, match='pinned source changed'):
        builder.build(root, root/'experiments/capsule/point-shortcut.zip')
    with pytest.raises(ValueError, match='below experiments'):
        builder.build(root, tmp_path/'outside.zip')

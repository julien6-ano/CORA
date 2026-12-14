import copy
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts import package_jaxnav_selector_isolation_capsule as builder
from scripts import verify_jaxnav_selector_isolation_capsule as verifier


def archive_source():
    return json.loads((builder.ROOT / verifier.REPORT).read_text())


def make_root(tmp_path):
    for name in (*builder.INPUTS, 'scripts/verify_jaxnav_selector_isolation_capsule.py'):
        dest = tmp_path / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((builder.ROOT / name).read_bytes())
    return tmp_path


def test_summary_recomputed_from_raw_and_failures_rejected():
    report = archive_source()
    result = verifier.check_report(report)
    assert set(result) == {'isolated', 'shared'}
    altered = copy.deepcopy(report)
    altered['units'][0]['repetitions'][0]['measurements']['cora']['wall_seconds'] = 999.
    altered['units'][0]['repetitions'][1]['measurements']['cora']['wall_seconds'] = 999.
    with pytest.raises(ValueError):
        verifier.check_report(altered)
    altered = copy.deepcopy(report)
    altered['failures'] = [{'message': 'failed'}]
    with pytest.raises(ValueError, match='scope or failures'):
        verifier.check_report(altered)


def test_build_extract_and_verify_reject_tampering(tmp_path):
    root = make_root(tmp_path / 'source')
    dest = root / 'experiments/capsule/timing.zip'
    built = builder.build(root, dest)
    assert built['status'] == 'built'
    extracted = tmp_path / 'extract'
    with ZipFile(dest) as archive:
        archive.extractall(extracted)
    assert verifier.verify(extracted)['status'] == 'passed'
    target = extracted / verifier.REPORT
    target.write_bytes(target.read_bytes() + b' ')
    with pytest.raises(ValueError, match='changed capsule member'):
        verifier.verify(extracted)


def test_builder_rejects_changed_or_existing_inputs(tmp_path):
    root = make_root(tmp_path / 'source')
    source = root / verifier.PARAGRAPH
    source.write_bytes(source.read_bytes() + b' ')
    dest = root / 'experiments/capsule/timing.zip'
    with pytest.raises(ValueError, match='pinned source changed'):
        builder.build(root, dest)
    assert not dest.exists()
    with pytest.raises(ValueError, match='below experiments'):
        builder.build(root, tmp_path / 'outside.zip')

import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

from scripts import package_jaxnav_h3_catalog_replay as capsule


def sample_sources():
    plan = {'frozen_utc': 'date', 'plans': {'x': 1}}
    original = {
        capsule.PLAN: json.dumps(plan).encode(),
        capsule.PROJECT: b'[project.optional-dependencies]\ndiagrams=["private"]\ntest=["pytest"]\n',
        capsule.MAP: b'x = 1\nif __name__ == "__main__":\n    file_path = "/private/path"\n',
        capsule.BRASIER_PROJECT: b'description = "BRASIER (FLOMAS)"\n',
    }
    derived = {
        capsule.PLAN: b'{"plans":{"x":1}}',
        capsule.PROJECT: b'[project.optional-dependencies]\ntest=["pytest"]\n',
        capsule.MAP: b'x = 1\nif __name__ == "__main__":\n    file_path = "failure_maps/cosmic-waterfall-17"\n',
    }
    return original, derived


def test_redaction_is_narrow_and_refuses_scientific_changes():
    original, derived = sample_sources()
    out = capsule.redacted_sources(original, derived)
    assert b'FLOMAS' not in out[capsule.BRASIER_PROJECT]
    assert 'frozen_utc' not in json.loads(out[capsule.PLAN])
    changed = dict(derived, **{capsule.PLAN: b'{"plans":{"x":2}}'})
    with pytest.raises(ValueError, match='timestamp'):
        capsule.redacted_sources(original, changed)
    changed = dict(derived, **{capsule.MAP: derived[capsule.MAP].replace(b'x = 1', b'x = 2')})
    with pytest.raises(ValueError, match='outside'):
        capsule.redacted_sources(original, changed)
    changed = dict(derived, **{capsule.PROJECT: derived[capsule.PROJECT] + b'other=["x"]\n'})
    with pytest.raises(ValueError, match='optional dependency'):
        capsule.redacted_sources(original, changed)


def test_actual_derived_seal_covers_every_copied_source():
    members = capsule.prepare_members()
    seal = json.loads(members['snapshot/configs/jaxnav_deep_calibration_seal.json'])
    protocol = members['snapshot/' + seal['protocol']]
    assert capsule.sha(protocol) == seal['protocol_sha256']
    assert seal['assessment_seeds'] == [capsule.SEED]
    assert len(seal['source_hashes']) == 241
    assert all(capsule.sha(members['snapshot/' + path]) == digest
               for path, digest in seal['source_hashes'].items())
    assert b'FLOMAS' not in members['snapshot/' + capsule.BRASIER_PROJECT]
    assert b'DEFAULT_SNAPSHOT = ROOT / \'snapshot\'' in members['scripts/collect_jaxnav_h3_catalog.py']
    assert b'Original\nunit manifests and historical status are NOT included' in members['README.md']


def test_reference_comparator_checks_all_values_and_scores(tmp_path):
    members = capsule.prepare_members()
    (tmp_path / 'reference.json').write_bytes(members['reference.json'])
    (tmp_path / 'compare_reference.py').write_bytes(members['compare_reference.py'])
    ref = json.loads(members['reference.json'])
    status = {'status': 'complete', 'seed': ref['seed'], 'source_integrity_after_execution': 'verified',
              'catalogs': ref['catalogs'],
              'scores': {c: {'upper': ref['catalogs'][c]['upper_score']} for c in capsule.CONTEXTS}}
    output = tmp_path / 'replay'
    output.mkdir()
    path = output / 'status.json'
    path.write_text(json.dumps(status))
    cmd = [sys.executable, str(tmp_path / 'compare_reference.py'), str(output)]
    assert subprocess.run(cmd, capture_output=True).returncode == 0
    status['catalogs']['shared']['values'] = status['catalogs']['shared']['values'][:-1]
    path.write_text(json.dumps(status))
    assert subprocess.run(cmd, capture_output=True).returncode != 0


def test_build_refuses_existing_or_outside_destination(tmp_path, monkeypatch):
    root = tmp_path / 'workspace'
    (root / 'experiments').mkdir(parents=True)
    monkeypatch.setattr(capsule, 'ROOT', root)
    monkeypatch.setattr(capsule, 'prepare_members', lambda: {'README.md': b'test\n'})
    dest = root / 'experiments/replay.zip'
    capsule.build(dest)
    with ZipFile(dest) as archive:
        assert archive.read('README.md') == b'test\n'
    with pytest.raises(ValueError, match='new path'):
        capsule.build(dest)
    with pytest.raises(ValueError, match='new path'):
        capsule.build(root / 'outputs/replay.zip')

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from scripts import build_jaxnav_cohort_replay as builder


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def test_archived_reference_integrity_and_cohort_membership(tmp_path: Path, monkeypatch):
    seeds = list(range(200))
    seal = tmp_path / 'seal.json'
    seal.write_text(json.dumps({'assessment_seeds': seeds}))
    seal_sha = digest(seal.read_bytes())
    monkeypatch.setattr(builder, 'SEAL_SHA', seal_sha)
    monkeypatch.setattr(builder, 'PROTOCOL_SHA', 'protocol')
    campaign = tmp_path / 'campaign'
    bank = io.BytesIO()
    np.savez(bank, samples=np.array([0.0, 1.0]))
    for seed in seeds:
        unit = campaign / '1' / 'units' / f'jaxnav-{seed}'
        unit.mkdir(parents=True)
        status = {'status':'complete', 'seed':seed, 'domain':'jaxnav', 'stage':'assessment',
                  'source_integrity_after_execution':'verified', 'seal_sha256':seal_sha,
                  'protocol_sha256':'protocol'}
        (unit/'status.json').write_text(json.dumps(status))
        names = ['results.json', 'physical_probes.npz'] + [
            f'jaxnav_raw/{context}_2/seed_{seed}/values.json' for context in ('isolated','shared')]
        files = {}
        for name in names:
            path = unit/name
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = b'{}' if name.endswith('.json') else bank.getvalue()
            path.write_bytes(payload)
            files[name] = digest(payload)
        (unit/'manifest.json').write_text(json.dumps({'files':files}))
    found, members = builder.reference_members(campaign, seal)
    assert found == seeds
    assert len(members) == 800
    (campaign/'1/units/jaxnav-1/results.json').write_text('{"changed":true}')
    with pytest.raises(ValueError, match='manifest mismatch'):
        builder.reference_members(campaign, seal)


def test_rejects_sensitive_tokens_and_object_arrays():
    with pytest.raises(ValueError, match='identifying token'):
        builder.check_member('SHA256SUMS', b'/home/jsoule/example')
    bank = io.BytesIO()
    np.savez(bank, samples=np.array(['private'], dtype=object))
    with pytest.raises(ValueError, match='Object arrays'):
        builder.check_member('physical_probes.npz', bank.getvalue())


def test_builder_forbids_overwrite_and_checksums_members(tmp_path: Path, monkeypatch):
    (tmp_path/'experiments').mkdir()
    monkeypatch.setattr(builder, 'ROOT', tmp_path)
    monkeypatch.setattr(builder, 'archive_members', lambda: {'source.txt': b'source'})
    monkeypatch.setattr(builder, 'reference_members', lambda: ([7], {'reference/7/data': b'data'}))
    output = tmp_path/'experiments/capsule.zip'
    builder.build(output)
    with ZipFile(output) as archive:
        manifest = archive.read('SHA256SUMS').decode()
        assert f'{digest(b"data")}  reference/7/data\n' in manifest
        assert json.loads(archive.read('seeds.json')) == [7]
        notice = archive.read('README.md').decode()
        assert 'Relative experiment paths, dates embedded in names' in notice
        assert 'seeds remain and can support linkage' in notice
    with pytest.raises(ValueError, match='new path'):
        builder.build(output)

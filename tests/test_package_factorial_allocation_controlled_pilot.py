import hashlib
import json
from zipfile import ZipFile

import pytest

from scripts import factorial_allocation_controlled_pilot as pilot
from scripts import package_factorial_allocation_controlled_pilot as capsule
from scripts.verify_factorial_allocation_controlled_pilot import verify


def small_config():
    config = json.loads((pilot.ROOT/'configs/factorial_allocation_controlled_pilot_20261212_v1.json').read_text())
    config['settings'] = [
        {'groups': 2, 'star_samples_per_edit': [3, 6, 9]},
        {'groups': 3, 'star_samples_per_edit': [4, 8, 12]},
    ]
    config['trials_per_cell'] = 5
    config['bootstrap_resamples'] = 10
    config['assessment_seed'], config['bootstrap_seed'] = 31, 32
    return config


def test_capsule_rechecks_and_does_not_overwrite(tmp_path, monkeypatch):
    config = small_config()
    monkeypatch.setattr(pilot, 'ROOT', tmp_path)
    source = tmp_path/'input.json'
    source.write_text(json.dumps(config))
    folder = tmp_path/'experiments'/'controlled'
    pilot.create_freeze(source, folder)
    pilot.run_frozen(folder)
    result_hash = hashlib.sha256((folder/'results.json').read_bytes()).hexdigest()
    target = tmp_path/'capsule.zip'
    result = capsule.build(folder, target, result_hash)
    assert result['status'] == 'built' and result['checked_cells'] == 24
    with ZipFile(target) as archive:
        assert {'README.txt', 'SHA256SUMS', 'results.json', 'verify.py', 'freeze.json'} <= set(archive.namelist())
        archive.extractall(tmp_path/'extract')
    assert verify(tmp_path/'extract')['status'] == 'passed'
    with pytest.raises(FileExistsError):
        capsule.build(folder, target, result_hash)
    (folder/'results.json').write_text('{}')
    with pytest.raises(ValueError, match='fingerprint'):
        capsule.build(folder, tmp_path/'bad.zip', result_hash)


def test_capsule_rejects_known_identifier_in_notice(tmp_path, monkeypatch):
    config = small_config()
    monkeypatch.setattr(pilot, 'ROOT', tmp_path)
    source = tmp_path/'input.json'
    source.write_text(json.dumps(config))
    folder = tmp_path/'experiments'/'controlled'
    pilot.create_freeze(source, folder)
    pilot.run_frozen(folder)
    result_hash = hashlib.sha256((folder/'results.json').read_bytes()).hexdigest()
    monkeypatch.setattr(capsule, 'README', '/home/test/private')
    with pytest.raises(ValueError, match='identifying'):
        capsule.build(folder, tmp_path/'bad.zip', result_hash)

import hashlib
from zipfile import ZipFile

import pytest

from scripts import package_certificate_numerical_audit as capsule
from scripts import verify_certificate_numerical_audit as verifier


def test_capsule_extracts_and_checks_current_numerical_cases(tmp_path):
    dest = tmp_path/'certificate-audit.zip'
    built = capsule.build(capsule.ROOT, dest)
    assert built['sha256'] == hashlib.sha256(dest.read_bytes()).hexdigest()
    root = tmp_path/'extracted'
    with ZipFile(dest) as archive:
        assert set(archive.namelist()) == {'README.txt', 'SHA256SUMS', 'certificates.py', 'verify.py'}
        archive.extractall(root)
    verifier.verify_checksums(root)
    result = verifier.verify_cases(root/'certificates.py')
    assert result['status'] == 'passed'
    assert result['direct_fallback_and_telemetry']
    with pytest.raises(FileExistsError):
        capsule.build(capsule.ROOT, dest)


def test_capsule_refuses_missing_sources_and_known_identifiers(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='missing'):
        capsule.build(tmp_path, tmp_path/'missing.zip')
    monkeypatch.setattr(capsule, 'README', '/home/test/private')
    with pytest.raises(ValueError, match='identifying'):
        capsule.build(capsule.ROOT, tmp_path/'unsafe.zip')


def test_standalone_verifier_rejects_modified_members(tmp_path):
    dest = tmp_path/'certificate-audit.zip'
    capsule.build(capsule.ROOT, dest)
    root = tmp_path/'extracted'
    with ZipFile(dest) as archive:
        archive.extractall(root)
    (root/'certificates.py').write_text('# replaced\n')
    with pytest.raises(ValueError, match='Changed capsule member'):
        verifier.verify_checksums(root)


def test_standalone_verifier_refuses_incomplete_or_unsafe_manifest(tmp_path):
    root = tmp_path/'capsule'
    root.mkdir()
    (root/'SHA256SUMS').write_text('0'*64 + '  ../../outside\n')
    with pytest.raises(ValueError, match='manifest'):
        verifier.verify_checksums(root)

"""Checks for the generated supplement and standalone witness archive."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

from scripts import generate_brasier_cascade_supplement as generator

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'experiments/brasier_witness_bundle_20261213.zip'
ARCHIVE_SHA256 = 'e296762f4ecf01bccd9873dc007329e16a24f0393a58bdd96ab3e7ebe5c5a7aa'


def synthetic_reports():
    groups = {f'{context}/{access}': {'checked_views': 86, 'matching_abstentions': 86,
                                    'support_witnesses': 86}
              for context in ('forecast_day', 'open_season') for access in ('full', 'restricted')}
    timings = {name: {'median': .001, 'min': .0009, 'max': .0011}
               for name in ('witness', 'cascade', 'lower_only', 'full_intervals')}
    calls = {'witness': 0, 'cascade': 0, 'lower_only': 36, 'full_intervals': 71}
    return ({'status': 'complete', 'summary': groups},
            {'status': 'complete', 'records': [{'context': c, 'seconds': timings,
                                               'linprog_calls_separate_untimed': calls}
                                              for c in ('forecast_day', 'open_season')]})


def install_reports(monkeypatch, tmp_path):
    reports = {}
    for key, data in zip(('audit', 'pilot'), synthetic_reports()):
        path = tmp_path / (key + '.json')
        raw = json.dumps(data).encode()
        path.write_bytes(raw)
        reports[key] = (str(path), sha256(raw).hexdigest())
    monkeypatch.setattr(generator, 'REPORTS', reports)
    monkeypatch.setattr(generator, 'OUTPUT', tmp_path / 'generated.tex')
    return reports


def test_generator_derives_results_from_pinned_reports(monkeypatch, tmp_path):
    install_reports(monkeypatch, tmp_path)
    generator.main()
    text = generator.OUTPUT.read_text()
    assert '344 views' in text and '86 territories per context' in text
    assert '1.000 [0.900, 1.100]' in text
    assert '0, 0, 36 and 71' in text
    assert 'not confidence intervals' in text


def test_generator_rejects_report_corruption(monkeypatch, tmp_path):
    reports = install_reports(monkeypatch, tmp_path)
    path = Path(reports['audit'][0])
    path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(ValueError, match='fingerprint mismatch'):
        generator.main()
    assert not generator.OUTPUT.exists()


def test_archive_verifies_and_detects_a_corrupted_projected_box(tmp_path):
    assert sha256(ARCHIVE.read_bytes()).hexdigest() == ARCHIVE_SHA256
    with zipfile.ZipFile(ARCHIVE) as archive:
        archive.extractall(tmp_path)
    command = [sys.executable, str(tmp_path / 'verify.py')]
    success = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=False)
    assert success.returncode == 0, success.stderr
    assert 'OK: 344 views' in success.stdout
    boxes = tmp_path / 'projected_boxes.json'
    boxes.write_bytes(boxes.read_bytes() + b' ')
    failure = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=False)
    assert failure.returncode != 0
    assert 'fingerprint mismatch: projected_boxes.json' in failure.stderr

    # Even if the manifest is recomputed, an invalid witness is rejected.
    data = json.loads(boxes.read_text())
    data['views'][0]['witness_value'] = -1.0
    boxes.write_text(json.dumps(data))
    manifest_path = tmp_path / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['sha256']['projected_boxes.json'] = sha256(boxes.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    invalid = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=False)
    assert invalid.returncode != 0
    assert 'witness outside assumed support' in invalid.stderr

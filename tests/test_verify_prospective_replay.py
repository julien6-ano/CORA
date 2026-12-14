"""Checks for the no-simulation historical archive preflight."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("verify_prospective_replay", ROOT / "scripts" / "verify_prospective_replay.py")
VERIFY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VERIFY)


def test_original_archive_preflight_never_launches_subprocess(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("preflight must not launch a subprocess")
    monkeypatch.setattr(subprocess, "run", forbidden)
    result = VERIFY.verify_archive(VERIFY.DEFAULT_ARCHIVE)
    assert result["status"] == "ok"
    assert result["source_files"] == 234
    assert result["scenes"] == 86
    assert result["simulations_run"] == 0
    assert not (VERIFY.DEFAULT_ARCHIVE / "__preflight_no_output__").exists()


@pytest.mark.parametrize("target,expected", [
    ("inputs/pilot_manifest.json", "Pilot provenance"),
    ("third_party/brasier/README.md", "BRASIER provenance"),
    ("src/cora/reconfiguration/prospective.py", "Scientific sources"),
])
def test_preflight_rejects_modified_archive(tmp_path, target, expected):
    archive = tmp_path / "archive"
    shutil.copytree(VERIFY.DEFAULT_ARCHIVE, archive)
    path = archive / target
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match=expected):
        VERIFY.verify_archive(archive)


def test_preflight_rejects_changed_calibration(tmp_path):
    archive = tmp_path / "archive"
    shutil.copytree(VERIFY.DEFAULT_ARCHIVE, archive)
    path = archive / "inputs" / "final_config.json"
    config = json.loads(path.read_text())
    config["secondary_calibration"]["delta"] /= 2
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="calibration content SHA-256"):
        VERIFY.verify_archive(archive)


def test_preflight_rejects_resealed_scientific_change(tmp_path):
    archive = tmp_path / "archive"
    shutil.copytree(VERIFY.DEFAULT_ARCHIVE, archive)
    path = archive / "inputs" / "final_config.json"
    config = json.loads(path.read_text())
    config["jaxnav"]["horizon"] += 1
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Scientific protocol SHA-256"):
        VERIFY.verify_archive(archive)

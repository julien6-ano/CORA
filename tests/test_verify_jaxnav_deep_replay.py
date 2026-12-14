"""Checks for the no-simulation JaxNav archive preflight."""
import importlib.util
import json
from pathlib import Path
import shutil

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("verify_jaxnav_deep_replay", ROOT / "scripts" / "verify_jaxnav_deep_replay.py")
VERIFY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VERIFY)


def test_original_archive_preflight():
    result = VERIFY.verify_archive(VERIFY.DEFAULT_ARCHIVE)
    assert result == {"status": "ok", "source_files": 241, "final_scenes": 200,
                      "calibration_scenes": 80, "simulations_run": 0}


@pytest.mark.parametrize("target,expected", [
    ("src/cora/reconfiguration/prospective.py", "Scientific source mismatch"),
    ("third_party/brasier/README.md", "BRASIER provenance mismatch"),
    ("configs/jaxnav_deep_final_protocol.json", "Final protocol differs"),
    ("configs/jaxnav_deep_calibration_seal.json", "Derived calibration seal mismatch"),
])
def test_preflight_rejects_modified_archive(tmp_path, target, expected):
    archive = tmp_path / "archive"
    shutil.copytree(VERIFY.DEFAULT_ARCHIVE, archive)
    path = archive / target
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match=expected):
        VERIFY.verify_archive(archive)


def test_preflight_rejects_new_unsealed_source(tmp_path):
    archive = tmp_path / "archive"
    shutil.copytree(VERIFY.DEFAULT_ARCHIVE, archive)
    (archive / "src" / "cora" / "unsealed.py").write_text("pass\n")
    with pytest.raises(ValueError, match="source paths differ"):
        VERIFY.verify_archive(archive)


def test_preflight_rejects_changed_calibration_scores(tmp_path):
    archive = tmp_path / "archive"
    shutil.copytree(VERIFY.DEFAULT_ARCHIVE, archive)
    path = archive / "configs" / "jaxnav_deep_final_seal.json"
    config = json.loads(path.read_text())
    config["calibration_bounds"]["shared"]["scores_upper"][0] += 1
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="calibration bounds differ"):
        VERIFY.verify_archive(archive)

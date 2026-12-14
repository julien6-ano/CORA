"""Check reference comparisons without executing a simulator."""
import importlib.util
import json
from pathlib import Path
import shutil

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "evidence/prospective-reference"
spec = importlib.util.spec_from_file_location(
    "verify_prospective_reference", ROOT / "scripts/verify_prospective_reference.py"
)
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


@pytest.fixture
def candidate(tmp_path):
    target = tmp_path / "run"
    shutil.copytree(REFERENCE, target)
    return target


def test_recorded_units_are_self_consistent(candidate):
    verify.verify(REFERENCE, candidate, atol=0, rtol=0)


def test_sealed_jaxnav_value_change_obeys_numeric_tolerance(candidate):
    folder = candidate / verify.JAXNAV
    path = folder / "values.json"
    data = json.loads(path.read_text())
    data["values"][0] += 5e-7
    path.write_text(json.dumps(data))
    seal_path = folder / "COMPLETED.json"
    seal = json.loads(seal_path.read_text())
    seal["files"]["values.json"] = verify.digest(path)
    seal_path.write_text(json.dumps(seal))
    verify.verify(REFERENCE, candidate, atol=1e-6, rtol=0)
    with pytest.raises(ValueError, match="JaxNav values differs"):
        verify.verify(REFERENCE, candidate, atol=0, rtol=0)


def test_jaxnav_modified_without_updated_seal_is_rejected(candidate):
    (candidate / verify.JAXNAV / "values.json").write_text("{}")
    with pytest.raises(ValueError, match="altered JaxNav artifact"):
        verify.verify(REFERENCE, candidate)


@pytest.mark.parametrize("key", ["observations_normalized_return", "observations_indices"])
def test_brasier_changed_bank_is_detected_even_with_updated_scene_hash(candidate, key):
    folder = candidate / verify.BRASIER
    path = folder / "raw_banks.npz"
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    arrays[key].flat[0] += 1
    np.savez_compressed(path, **arrays)
    scene_path = folder / "scene.json"
    scene = json.loads(scene_path.read_text())
    scene["metadata"]["raw_banks_sha256"] = verify.digest(path)
    scene_path.write_text(json.dumps(scene))
    with pytest.raises(ValueError, match="BRASIER " + key + " differs"):
        verify.verify(REFERENCE, candidate, atol=0, rtol=0)


def test_tolerance_does_not_hide_changes_in_integer_indices():
    with pytest.raises(ValueError, match="indices differs"):
        verify.compare_numeric("indices", [0, 2], [0, 1], atol=100, rtol=100)

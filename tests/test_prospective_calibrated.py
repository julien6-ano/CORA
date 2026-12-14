import copy
import hashlib
import json

import numpy as np
import pytest

from cora.reconfiguration.prospective_calibrated import calibrate_pilot, calibrated_view, evaluate_calibrated


def scene(seed):
    return {"format": "cora-prospective-scene-v1", "domain": "brasier", "context": "forecast_day", "scene_seed": seed,
        "states": [[0, 0], [1, 0], [0, 1], [1, 1]],
        "features": [[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]],
        "baseline": 0, "accessible": [0, 1, 2, 3], "targets": [0, 1, 2, 3], "costs": [0, .01, .01, .02],
        "experiments": [0, 1, 2], "means": [.2, .3, .4], "radii": [.1, .1, .1], "structural_bound": .1,
        "reference_means": [.2, .3, .4, .7], "assumptions": {f"H{i}": "assumed" for i in range(1, 6)},
        "seeds": {"development": [], "calibration": [seed*100 + 1, seed*100 + 2],
                  "observations": [seed*100 + 3, seed*100 + 4], "reference": [seed*100 + 5, seed*100 + 6]},
        "metadata": {"access": "full", "horizon": 120, "gamma": 1., "value_transform": "normalized",
                     "reference_radii": [.01]*4, "observation_counts": [2, 2, 2]}}


@pytest.fixture
def pilot(tmp_path):
    seed = 41
    folder = tmp_path / "brasier" / "forecast_day" / str(seed) / "full"
    folder.mkdir(parents=True)
    s = scene(seed)
    bank_path = folder / "raw_banks.npz"
    # Deliberately shuffled index orders exercise catalogue alignment.
    np.savez(bank_path, calibration_indices=[3, 0, 1, 2],
             calibration_normalized_return=[[.69,.71], [.19,.21], [.29,.31], [.39,.41]],
             reference_indices=[1, 3, 0, 2],
             reference_normalized_return=[[.299,.301], [.699,.701], [.199,.201], [.399,.401]],
             observations_normalized_return=np.array([[999.]]))
    s["metadata"]["raw_banks_sha256"] = hashlib.sha256(bank_path.read_bytes()).hexdigest()
    (folder / "scene.json").write_text(json.dumps(s))
    manifest = {"status": "complete", "config": {"stage": "pilot", "scene_seeds": [seed],
                "brasier": {"contexts": ["forecast_day"]}}, "config_sha256": "config-hash", "source_sha256": {"source": "hash"}}
    manifest["artifacts_sha256"] = {str(f.relative_to(tmp_path)): hashlib.sha256(f.read_bytes()).hexdigest()
                                    for f in (bank_path, folder / "scene.json")}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path


def test_exact_calculation_provenance_and_determinism(pilot):
    calibration = calibrate_pilot(pilot)
    assert calibration == calibrate_pilot(pilot)
    params = calibration["contexts"]["forecast_day"]
    assert params["eta"] == pytest.approx(.075)
    assert params["sigma"] == pytest.approx(2*.02/np.sqrt(2))
    assert params["territory_count"] == 1
    assert params["records"][0]["calibration_episodes_per_organization"] == 2
    assert calibration["sources"][0]["scene_seed"] == 41
    assert "two episodes" in " ".join(calibration["warnings"])
    assert calibration["stage"] == "exploratory_secondary_not_certifying"


def test_view_excludes_reference_and_selection_cannot_depend_on_it(pilot):
    calibration = calibrate_pilot(pilot)
    a = scene(42)
    b = copy.deepcopy(a)
    b["reference_means"] = [.8, .7, .6, .1]
    b["metadata"]["reference_radii"] = [.4]*4
    view = calibrated_view(a, calibration)
    assert "reference_means" not in view
    assert "reference_radii" not in view["metadata"]
    assert view == calibrated_view(b, calibration)
    sigma = calibration["contexts"]["forecast_day"]["sigma"]
    assert view["radii"] == pytest.approx([sigma*np.sqrt(2*np.log(6/.05)/2)]*3)
    with pytest.raises(ValueError, match="frozen"):
        calibrated_view(a, calibration, delta=.01)
    first, second = evaluate_calibrated(a, calibration), evaluate_calibrated(b, calibration)
    assert first["selection"] == second["selection"]
    assert first["evaluation"]["C3"] != second["evaluation"]["C3"]
    assert "not a certificate" in first["evaluation"]["analysis_role"]
    assert a["structural_bound"] == .1


def test_reject_leaks_tampering_and_incompatible_scenes(pilot):
    calibration = calibrate_pilot(pilot)
    with pytest.raises(ValueError, match="territory overlaps"):
        calibrated_view(scene(41), calibration)
    other = scene(42)
    other["seeds"]["observations"] = [4101]
    with pytest.raises(ValueError, match="episode keys overlap"):
        calibrated_view(other, calibration)
    other = scene(42)
    other["metadata"]["horizon"] = 121
    with pytest.raises(ValueError, match="incompatible"):
        calibrated_view(other, calibration)
    altered = copy.deepcopy(calibration)
    altered["contexts"]["forecast_day"]["sigma"] = 0
    with pytest.raises(ValueError, match="artifact SHA-256"):
        calibrated_view(scene(42), altered)
    raw = pilot / "brasier" / "forecast_day" / "41" / "full" / "raw_banks.npz"
    with raw.open("ab") as f:
        f.write(b"tampered")
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        calibrate_pilot(pilot)


def test_reject_nonpilot_and_too_few_calibration_episodes(pilot):
    manifest_path = pilot / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["config"]["stage"] = "final"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="completed pilot"):
        calibrate_pilot(pilot)
    manifest["config"]["stage"] = "pilot"
    manifest_path.write_text(json.dumps(manifest))
    raw = pilot / "brasier" / "forecast_day" / "41" / "full" / "raw_banks.npz"
    with np.load(raw) as bank:
        data = {k: bank[k] for k in bank.files}
    data["calibration_normalized_return"] = data["calibration_normalized_return"][:, :1]
    np.savez(raw, **data)
    sp = raw.parent / "scene.json"
    s = json.loads(sp.read_text())
    s["metadata"]["raw_banks_sha256"] = hashlib.sha256(raw.read_bytes()).hexdigest()
    sp.write_text(json.dumps(s))
    manifest["artifacts_sha256"][str(raw.relative_to(pilot))] = hashlib.sha256(raw.read_bytes()).hexdigest()
    manifest["artifacts_sha256"][str(sp.relative_to(pilot))] = hashlib.sha256(sp.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="insufficient calibration"):
        calibrate_pilot(pilot)


def test_coherent_postpilot_scene_and_bank_tampering_is_rejected(pilot):
    raw = pilot / "brasier" / "forecast_day" / "41" / "full" / "raw_banks.npz"
    raw.write_bytes(raw.read_bytes() + b"tampered")
    sp = raw.parent / "scene.json"
    data = json.loads(sp.read_text())
    data["metadata"]["raw_banks_sha256"] = hashlib.sha256(raw.read_bytes()).hexdigest()
    sp.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        calibrate_pilot(pilot)


def test_unsealed_historical_pilot_not_accepted_for_new_calibration(pilot):
    manifest_path = pilot / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.pop("artifacts_sha256")
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="lacks the required artifact hash"):
        calibrate_pilot(pilot)

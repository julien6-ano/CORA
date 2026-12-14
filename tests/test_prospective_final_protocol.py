import json
from pathlib import Path

import pytest

from cora.reconfiguration.prospective_final_protocol import _FIXED_SIMULATOR_PATHS, digest, make_protocol, write_protocol


def simulator_sources():
    result = {name: "hash-for-" + name for name in _FIXED_SIMULATOR_PATHS}
    result["third_party/brasier/src/brasier/mapgen.py"] = "mapgen-hash"
    return result


def pilot(tmp_path):
    cfg = {"format": "cora-prospective-campaign-v1", "stage": "pilot", "scene_seeds": [1, 2],
           "access": ["full", "restricted"],
           "controlled": {"count": 20, "master_seed": 984000},
           "jaxnav": {"contexts": ["isolated", "shared"], "prefix": 8,
                      "structural_bounds": {"isolated": 0.000001, "shared": 0.8}},
           "brasier": {"contexts": ["forecast_day", "open_season"], "experiment_count": 11,
                       "observation_repetitions": 8, "structural_bound": 0.1}}
    results = []
    for domain in ("jaxnav", "brasier"):
        for context in cfg[domain]["contexts"]:
            for seed in cfg["scene_seeds"]:
                for access in cfg["access"]:
                    prefix = 8 if domain == "jaxnav" else 11
                    budget = None if domain == "jaxnav" else 88
                    evaluation = {"format": "cora-prospective-result-v1", "domain": domain,
                                  "context": context, "scene_seed": seed, "access": access,
                                  "prefix": prefix, "budget": budget,
                                  "C3": {"cora": {"regret_reference_point": 0.1*seed},
                                         "best_observed": {"regret_reference_point": 0.1}}}
                    item = {"evaluation": evaluation, "selection": {}}
                    file = tmp_path / domain / context / str(seed) / access / "result.json"
                    file.parent.mkdir(parents=True)
                    file.write_text(json.dumps(item))
                    results.append(item)
    (tmp_path / "results.json").write_text(json.dumps(results))
    controlled = [{"evaluation": {"domain": "controlled", "context": context, "scene_seed": seed}}
                  for context in ("valid", "stress") for seed in range(984000, 984020)]
    (tmp_path / "controlled_results.json").write_text(json.dumps(controlled))
    (tmp_path / "controlled_report.json").write_text(json.dumps({"format": "cora-prospective-report-v1"}))
    manifest = {"status": "complete", "config": cfg, "config_sha256": "a", "source_sha256": simulator_sources(),
                "completed_analyses": len(results)}
    manifest["artifacts_sha256"] = {str(f.relative_to(tmp_path)): digest(f) for f in tmp_path.rglob("*") if f.is_file()}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def test_frozen_plan_groups_provenance_sample_and_seeds(tmp_path):
    path = pilot(tmp_path)
    result = make_protocol(path, simulator_sources(), maximum_scenes=40)
    assert result["stage"] == "final"
    assert result["pilot_manifest_sha256"] == digest(path)
    assert result["pilot_provenance"]["results_sha256"] == digest(tmp_path / "results.json")
    assert len(result["pilot_provenance"]["per_scene_result_sha256"]) == 16
    assert len(result["primary_analysis"]["family"]) == 8
    assert all(r["comparator"] == "best_observed" for r in result["primary_analysis"]["family"])
    assert {r["budget"] for r in result["primary_analysis"]["family"] if r["domain"] == "jaxnav"} == {None}
    assert {r["budget"] for r in result["primary_analysis"]["family"] if r["domain"] == "brasier"} == {88}
    assert not set(result["scene_seeds"]) & {1, 2}
    assert result["controlled"] == {"count": 100, "master_seed": 996000}
    assert not set(result["scene_seeds"]) & set(range(996000, 996100))
    assert len(result["scene_seeds"]) == 40
    assert result["sample_size_basis"]["capped"]
    assert result["sample_size_basis"]["pilot_insufficient_for_reliable_power"]
    assert not result["sample_size_basis"]["achieved_power_guaranteed"]
    assert result["jaxnav"]["structural_bounds"]["shared"] == 0.8
    assert result["brasier"]["structural_bound"] == 0.1
    assert "prohibited" in result["exclusions"]["outcome_based"]
    assert "no imputation" in result["exclusions"]["missing"]
    assert "no silent retry" in result["exclusions"]["retries"]
    assert "separately" in result["resource_accounting"]["calibration_and_reference_episodes"]
    assert "separately" in result["resource_accounting"]["reproducibility"]
    assert "does not separately time" in result["resource_accounting"]["timing_limit"]
    assert result == make_protocol(path, simulator_sources(), maximum_scenes=40)
    out = tmp_path / "frozen.json"
    write_protocol(out, result)
    written = json.loads(out.read_text())
    assert written["freeze_provenance"]["frozen_at_utc"].endswith("Z")
    assert "SHA-256 before every resource allocation" in written["freeze_provenance"]["allocation_requirement"]
    assert result["freeze_provenance"]["frozen_at_utc"] is None
    with pytest.raises(FileExistsError):
        write_protocol(out, result)


def test_incomplete_or_modified_pilot_cannot_freeze(tmp_path):
    path = pilot(tmp_path)
    manifest = json.loads(path.read_text())
    manifest["status"] = "failed"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="completed"):
        make_protocol(path, simulator_sources())
    manifest["status"] = "complete"
    path.write_text(json.dumps(manifest))
    first = tmp_path / "jaxnav/isolated/1/full/result.json"
    obj = json.loads(first.read_text())
    obj["evaluation"]["C3"]["cora"]["regret_reference_point"] = 999
    first.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        make_protocol(path, simulator_sources())


def test_zero_variance_never_claims_power(tmp_path):
    path = pilot(tmp_path)
    results_file = tmp_path / "results.json"
    results = json.loads(results_file.read_text())
    for item in results:
        row = item["evaluation"]
        row["C3"]["cora"]["regret_reference_point"] = 0.1
        f = tmp_path / row["domain"] / row["context"] / str(row["scene_seed"]) / row["access"] / "result.json"
        f.write_text(json.dumps(item))
    results_file.write_text(json.dumps(results))
    manifest = json.loads(path.read_text())
    manifest["artifacts_sha256"] = {str(f.relative_to(tmp_path)): digest(f) for f in tmp_path.rglob("*") if f.is_file() and f != path}
    path.write_text(json.dumps(manifest))
    result = make_protocol(path, simulator_sources())
    assert result["sample_size_basis"]["variance_unestimable"]
    assert result["sample_size_basis"]["selected_scenes_per_group"] == 30
    assert not result["sample_size_basis"]["achieved_power_guaranteed"]


def test_tampered_combined_and_per_scene_results_refused_even_when_mutually_consistent(tmp_path):
    path = pilot(tmp_path)
    combined = tmp_path / "results.json"
    rows = json.loads(combined.read_text())
    row = rows[0]["evaluation"]
    row["C3"]["cora"]["regret_reference_point"] = 999
    individual = tmp_path / row["domain"] / row["context"] / str(row["scene_seed"]) / row["access"] / "result.json"
    individual.write_text(json.dumps(rows[0]))
    combined.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        make_protocol(path, simulator_sources())


def test_simulator_source_mismatch_missing_or_added_file_refuses_calibration_transfer(tmp_path):
    path = pilot(tmp_path)
    variants = []
    changed = simulator_sources()
    changed["src/cora/reconfiguration/physical.py"] = "changed"
    variants.append(changed)
    changed = simulator_sources()
    changed.pop("third_party/brasier/src/brasier/env.py")
    variants.append(changed)
    changed = simulator_sources()
    changed["third_party/brasier/src/brasier/new_controller.py"] = "new"
    variants.append(changed)
    for changed in variants:
        with pytest.raises(ValueError, match="simulator/controller/adapter"):
            make_protocol(path, changed)

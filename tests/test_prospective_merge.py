import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
from cora.reconfiguration.prospective_merge import merge

ROOT = Path(__file__).resolve().parents[1]


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(domain, context, seed, access, calibration=None):
    prefix = 8 if domain == "jaxnav" else 11
    budget = None if domain == "jaxnav" else 88
    scores = {m: {"regret_reference_point": .1, "gain_reference_point": 0.,
                  "abstained": True, "selected_untested": False, "harmful_reference_point": False}
              for m in ("cora", "best_observed", "status_quo", "point_estimate")}
    evaluation = {"format": "cora-prospective-result-v1", "domain": domain, "context": context,
                  "scene_seed": seed, "access": access, "prefix": prefix, "budget": budget,
                  "C1": {"identifiable_fraction": .8, "finite_fraction": .8, "mean_finite_width": 1.,
                         "mean_untested_finite_width": 2., "mean_untested_bias_amplification": 4.},
                  "C2": {"model_status": "compatible"}, "C3": scores, "assumptions": {}}
    if calibration:
        evaluation["calibration_sha256"] = calibration
    return {"selection": {}, "evaluation": evaluation}


def fixture_campaign(tmp_path):
    sources = {"src/cora/method.py": "aa"}
    cfg = {"format": "cora-prospective-campaign-v1", "stage": "final", "scene_seeds": [101, 102, 103, 104],
           "access": ["full", "restricted"], "final_source_sha256": sources,
           "jaxnav": {"contexts": ["isolated", "shared"], "prefix": 8},
           "brasier": {"contexts": ["forecast_day", "open_season"], "experiment_count": 11, "observation_repetitions": 8},
           "controlled": {"count": 2, "master_seed": 996000},
           "secondary_calibration": {"calibration_sha256": "calibration"}}
    family = []
    for domain in ("jaxnav", "brasier"):
        for context in cfg[domain]["contexts"]:
            for access in cfg["access"]:
                family.append({"domain": domain, "context": context, "access": access,
                               "prefix": 8 if domain == "jaxnav" else 11,
                               "budget": None if domain == "jaxnav" else 88, "comparator": "best_observed"})
    cfg["primary_analysis"] = {"family": family, "bootstrap_repetitions": 100, "bootstrap_seed": 370041}
    config = tmp_path / "protocol.json"
    write(config, cfg)
    shards = []
    for idx in range(2):
        root = tmp_path / f"shard-{idx}"
        root.mkdir()
        shard_seeds = cfg["scene_seeds"][idx::2]
        results, calibrated = [], []
        for domain in ("jaxnav", "brasier"):
            for context in cfg[domain]["contexts"]:
                for seed in shard_seeds:
                    if domain == "jaxnav":
                        seal = root / "jaxnav_raw" / f"{context}_2" / f"seed_{seed}" / "COMPLETED.json"
                        write(seal, {"seed": seed})
                    for access in cfg["access"]:
                        folder = root / domain / context / str(seed) / access
                        folder.mkdir(parents=True)
                        scene = {"domain": domain, "context": context, "scene_seed": seed,
                                 "metadata": {"access": access}}
                        if domain == "jaxnav":
                            scene["metadata"]["source_scene_seal_sha256"] = sha(seal)
                        else:
                            bank = folder / "raw_banks.npz"
                            bank.write_bytes(b"mock archived bank")
                            scene["metadata"]["raw_banks_sha256"] = sha(bank)
                        result = record(domain, context, seed, access)
                        write(folder / "scene.json", scene)
                        write(folder / "result.json", result)
                        results.append(result)
                        if domain == "brasier":
                            entry = record(domain, context, seed, access, "calibration")
                            write(folder / "calibrated_result.json", entry)
                            calibrated.append(entry)
        write(root / "results.json", results)
        write(root / "calibrated_results.json", calibrated)
        write(root / "jaxnav_raw" / "manifest.json", {"nested": "must be hashed"})
        if idx == 0:
            controlled = [record("controlled", c, s, "restricted") for c in ("valid", "stress")
                          for s in (996000, 996001)]
            write(root / "controlled_results.json", controlled)
            write(root / "controlled_report.json", {"format": "cora-prospective-report-v1"})
        manifest = {"status": "complete", "config": cfg, "config_sha256": sha(config),
                    "source_sha256": sources, "shard": {"index": idx, "count": 2, "scene_seeds": shard_seeds},
                    "completed_analyses": len(results)}
        manifest["artifacts_sha256"] = {str(f.relative_to(root)): sha(f) for f in root.rglob("*") if f.is_file()}
        write(root / "manifest.json", manifest)
        shards.append(root)
    return config, shards


def test_merge_all_shards_and_fixed_family_without_input_mutation(tmp_path):
    config, shards = fixture_campaign(tmp_path)
    before = [sha(root / "manifest.json") for root in shards]
    output = tmp_path / "merged"
    result = merge(config, shards[::-1], output)
    assert result["results_count"] == 32
    assert result["calibrated_results_count"] == 16
    assert result["controlled_results_count"] == 4
    assert result["primary_family_size"] == 8
    report = json.loads((output / "report.json").read_text())
    assert report["family_status"] == "caller_declared_before_analysis"
    assert report["family_size"] == 8
    assert [sha(root / "manifest.json") for root in shards] == before
    with pytest.raises(FileExistsError):
        merge(config, shards, output)


def test_missing_or_duplicate_shards_and_tampered_output_refused(tmp_path):
    config, shards = fixture_campaign(tmp_path)
    with pytest.raises(ValueError, match="every index"):
        merge(config, shards[:1], tmp_path / "out1")
    with pytest.raises(ValueError, match="Distinct"):
        merge(config, [shards[0], shards[0]], tmp_path / "out2")
    (shards[1] / "results.json").write_text("[]")
    with pytest.raises(ValueError, match="artifact"):
        merge(config, shards, tmp_path / "out3")
    assert not (tmp_path / "out3").exists()


def test_bad_source_partition_and_family_refused(tmp_path):
    config, shards = fixture_campaign(tmp_path)
    path = shards[1] / "manifest.json"
    original = json.loads(path.read_text())
    changed = copy.deepcopy(original)
    changed["source_sha256"]["src/cora/method.py"] = "wrong"
    write(path, changed)
    with pytest.raises(ValueError, match="source fingerprints"):
        merge(config, shards, tmp_path / "out1")
    changed = copy.deepcopy(original)
    changed["shard"]["scene_seeds"] = [101, 102]
    write(path, changed)
    with pytest.raises(ValueError, match="partition"):
        merge(config, shards, tmp_path / "out2")
    write(path, original)
    changed_cfg = json.loads(config.read_text())
    changed_cfg["primary_analysis"]["family"].pop()
    write(config, changed_cfg)
    with pytest.raises(ValueError, match="Primary family"):
        merge(config, shards, tmp_path / "out3")


def test_missing_record_refused_even_when_outer_hash_is_recomputed(tmp_path):
    config, shards = fixture_campaign(tmp_path)
    file = shards[0] / "results.json"
    records = json.loads(file.read_text())
    records.pop()
    write(file, records)
    manifest_path = shards[0] / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["artifacts_sha256"]["results.json"] = sha(file)
    write(manifest_path, manifest)
    with pytest.raises(ValueError, match="missing, duplicate"):
        merge(config, shards, tmp_path / "out")


def test_nested_manifest_is_part_of_shard_integrity(tmp_path):
    config, shards = fixture_campaign(tmp_path)
    (shards[0] / "jaxnav_raw" / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="artifact"):
        merge(config, shards, tmp_path / "out")


def test_runner_shards_are_stable_and_only_final():
    spec = importlib.util.spec_from_file_location("run_prospective_campaign", ROOT / "scripts/run_prospective_campaign.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = {"stage": "final", "scene_seeds": [1, 2, 3, 4, 5]}
    a, ma = mod.shard_seeds(cfg, 0, 2)
    b, mb = mod.shard_seeds(cfg, 1, 2)
    assert a == [1, 3, 5] and b == [2, 4]
    assert not set(a) & set(b) and ma["count"] == mb["count"] == 2
    for index, count in [(0, None), (2, 2), (-1, 2), (0, 6)]:
        with pytest.raises(ValueError):
            mod.shard_seeds(cfg, index, count)
    with pytest.raises(ValueError, match="only"):
        mod.shard_seeds({"stage": "pilot", "scene_seeds": [1]}, 0, 1)

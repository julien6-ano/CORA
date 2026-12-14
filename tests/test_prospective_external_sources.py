"""Tests for external simulator provenance, without running a campaign."""
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def runner():
    spec = importlib.util.spec_from_file_location(
        "run_prospective_campaign", ROOT / "scripts/run_prospective_campaign.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_external_engine_recorded_with_distinct_provenance(tmp_path, monkeypatch):
    from cora.reconfiguration import brasier_external

    module = runner()
    checkout = tmp_path / "cora-checkout"
    for relative in ("pyproject.toml", "requirements-lock.txt",
                     "scripts/run_prospective_campaign.py",
                     "scripts/generate_icaps_conditioned_values.py",
                     "scripts/freeze_prospective_final.py",
                     "scripts/merge_prospective_campaign.py",
                     "third_party/JaxMARL/jaxmarl/__init__.py"):
        path = checkout / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# fixture\n")
    monkeypatch.setattr(module, "ROOT", checkout)
    monkeypatch.setattr(module, "__file__", str(checkout / "scripts/run_prospective_campaign.py"))
    external = tmp_path / "brasier-checkout"
    package = external / "src/brasier"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("# test engine\n")
    (external / "pyproject.toml").write_text("[build-system]\n")
    monkeypatch.setenv("CORA_BRASIER_DIR", str(external))
    verified = []
    monkeypatch.setattr(brasier_external, "load_external_brasier", verified.append)

    hashes = module.sources()
    assert verified == [str(external)]
    assert hashes["external/BRASIER/src/brasier/__init__.py"] == module.sha256(package / "__init__.py")
    assert hashes["external/BRASIER/pyproject.toml"] == module.sha256(external / "pyproject.toml")
    assert not any(key.startswith("third_party/brasier/") for key in hashes)
    (checkout / "third_party/JaxMARL/jaxmarl/__init__.py").unlink()
    with pytest.raises(FileNotFoundError, match="JaxMARL"):
        module.sources()


def test_external_checkout_cannot_be_used_to_claim_historical_final_replay(tmp_path, monkeypatch):
    module = runner()
    monkeypatch.setenv("CORA_BRASIER_DIR", str(tmp_path / "brasier"))
    config = tmp_path / "final.json"
    config.write_text(json.dumps({"format": "cora-prospective-campaign-v1", "stage": "final"}))
    destination = tmp_path / "new-results"
    with pytest.raises(ValueError, match="Historical final seals"):
        module.run(config, destination)
    assert not destination.exists()


@pytest.mark.parametrize("explicit", [False, True])
def test_pilot_passes_bundled_or_explicit_engine_to_process_and_child(tmp_path, monkeypatch, explicit):
    module = runner()
    monkeypatch.setattr(module, "ROOT", tmp_path)
    bundled = tmp_path / "dependencies/BRASIER"
    bundled.mkdir(parents=True)
    other = tmp_path / "another-checkout"
    monkeypatch.delenv("CORA_BRASIER_DIR", raising=False)
    if explicit:
        monkeypatch.setenv("CORA_BRASIER_DIR", str(other))
    expected = str(other if explicit else bundled)
    assert module.external_brasier_directory() == expected
    monkeypatch.setattr(module, "sources", lambda **kwargs: {"fixture": "hash"})
    monkeypatch.setattr(module.platform, "platform", lambda: "test platform")

    class StopBeforeSimulation(Exception):
        pass

    def stop_before_subprocess(command, *, cwd, env, **kwargs):
        assert module.os.environ["CORA_BRASIER_DIR"] == expected
        assert env["CORA_BRASIER_DIR"] == expected
        raise StopBeforeSimulation

    monkeypatch.setattr(module.subprocess, "run", stop_before_subprocess)
    config = tmp_path / "pilot.json"
    config.write_text(json.dumps({
        "format": "cora-prospective-campaign-v1", "stage": "pilot",
        "scene_seeds": [1], "access": ["full", "restricted"],
        "jaxnav": {"contexts": ["isolated"], "horizon": 1, "gamma": 0.99},
    }))
    with pytest.raises(StopBeforeSimulation):
        module.run(config, tmp_path / "new-results")
    manifest = json.loads((tmp_path / "new-results/manifest.json").read_text())
    assert manifest["status"] == "failed"


def test_historical_source_mode_does_not_use_bundled_checkout(tmp_path, monkeypatch):
    module = runner()
    checkout = tmp_path / "cora"
    for relative in ("pyproject.toml", "requirements-lock.txt",
                     "scripts/run_prospective_campaign.py",
                     "scripts/generate_icaps_conditioned_values.py",
                     "scripts/freeze_prospective_final.py",
                     "scripts/merge_prospective_campaign.py",
                     "third_party/brasier/pyproject.toml",
                     "third_party/brasier/CORA_PROVENANCE.json",
                     "third_party/brasier/src/brasier/env.py"):
        path = checkout / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# fixture\n")
    (checkout / "dependencies/BRASIER").mkdir(parents=True)
    monkeypatch.setattr(module, "ROOT", checkout)
    monkeypatch.setattr(module, "__file__", str(checkout / "scripts/run_prospective_campaign.py"))
    monkeypatch.delenv("CORA_BRASIER_DIR", raising=False)
    hashes = module.sources(legacy=True)
    assert "third_party/brasier/src/brasier/env.py" in hashes
    assert not any(key.startswith("external/BRASIER/") for key in hashes)

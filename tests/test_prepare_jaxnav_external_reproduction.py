"""Preflight the metadata-redacted baseline package without simulations."""
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "prepare_jaxnav_external_reproduction", ROOT / "scripts/prepare_jaxnav_external_reproduction.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_preflight_seal_and_frozen_runner_match(tmp_path):
    output = tmp_path / "work"
    seal = module.prepare(output)
    original = module.read_json(ROOT / "configs/external_baseline_jaxnav_v2_seal.json")
    assert seal["assessment_seeds"] == original["assessment_seeds"]
    assert seal["protocol_sha256"] == original["protocol_sha256"]
    assert seal["privacy_derivation"]["historical_seal_sha256"] == module.sha256(
        ROOT / "configs/external_baseline_jaxnav_v2_seal.json"
    )
    assert module.sha256(output / module.SEAL) != module.sha256(ROOT / module.SEAL)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(output / "src"), str(output / "scripts")))
    check = "import json;from run_decision_probe_campaign import source_hashes;" \
            "assert source_hashes()==json.load(open('configs/external_baseline_jaxnav_v2_seal.json'))['source_hashes']"
    subprocess.run([sys.executable, "-c", check], cwd=output, env=env, check=True)
    assert not (output / "units").exists()


def test_commands_cover_every_seed_then_analysis(tmp_path):
    seeds = [17, 91]
    calls = module.commands(tmp_path, seeds, "/python")
    assert len(calls) == 3
    assert [calls[i][calls[i].index("--seed") + 1] for i in range(2)] == ["17", "91"]
    assert calls[-1][1].endswith("analyze_external_baseline_jaxnav.py")
    assert calls[-1][calls[-1].index("--units") + 1] == str(tmp_path / "units")


def test_corrupt_archive_and_existing_output_are_rejected(tmp_path):
    capsule = tmp_path / "capsule"
    shutil.copytree(module.CAPSULE, capsule)
    archive = capsule / "derived-source.tar.gz"
    archive.write_bytes(archive.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="archive checksum"):
        module.prepare(tmp_path / "unused", capsule)
    with pytest.raises(FileExistsError):
        module.prepare(tmp_path, capsule)


def test_archive_rejects_path_traversal(tmp_path):
    capsule = tmp_path / "capsule"
    capsule.mkdir()
    archive = capsule / "derived-source.tar.gz"
    with tarfile.open(archive, "w:gz") as target:
        member = tarfile.TarInfo("../unsafe")
        member.size = 1
        target.addfile(member, io.BytesIO(b"x"))
    (capsule / "provenance.json").write_text(json.dumps({"derived_archive_sha256": module.sha256(archive)}))
    with pytest.raises(ValueError, match="Unsafe archive"):
        module.prepare(tmp_path / "work", capsule)
    assert not (tmp_path / "unsafe").exists()

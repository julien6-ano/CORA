#!/usr/bin/env python3
"""Prepare or run the derived JaxNav external-baseline cohort.

Preparation checks the new privacy-derived seal and does not simulate. The
optional run executes every fixed assessment seed before launching analysis.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile


ROOT = Path(__file__).resolve().parents[1]
CAPSULE = ROOT / "evidence/jaxnav-external-reproduction"
SEAL = Path("configs/external_baseline_jaxnav_v2_seal.json")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(output: Path, capsule: Path = CAPSULE) -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    archive_path = capsule / "derived-source.tar.gz"
    provenance = read_json(capsule / "provenance.json")
    if sha256(archive_path) != provenance["derived_archive_sha256"]:
        raise ValueError("Derived archive checksum mismatch")
    output.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive_path, "r:gz") as archive:
        members = archive.getmembers()
        names = [m.name for m in members]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate archive member")
        for item in members:
            path = PurePosixPath(item.name)
            if not item.isfile() or path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unsafe archive member: {item.name}")
        archive.extractall(output, filter="data")
    seal = read_json(output / SEAL)
    if sha256(output / SEAL) != provenance["derived_seal_sha256"]:
        raise ValueError("Derived seal checksum mismatch")
    if seal["privacy_derivation"]["historical_seal_sha256"] != provenance["original_seal_sha256"]:
        raise ValueError("Historical provenance mismatch")
    if len(seal["assessment_seeds"]) != 200 or len(set(seal["assessment_seeds"])) != 200:
        raise ValueError("Expected the complete, distinct 200-seed cohort")
    for field in ("source_hashes", "comparison_sources_sha256"):
        for name, expected in seal[field].items():
            path = (output / name).resolve()
            if not path.is_relative_to(output) or not path.is_file() or sha256(path) != expected:
                raise ValueError(f"Derived {field} mismatch: {name}")
    for name_key, hash_key in (("protocol", "protocol_sha256"),
                               ("comparison_spec", "comparison_spec_sha256"),
                               ("comparison_snapshot", "comparison_snapshot_sha256")):
        path = (output / seal[name_key]).resolve()
        if not path.is_relative_to(output) or sha256(path) != seal[hash_key]:
            raise ValueError(f"Derived {name_key} mismatch")
    legacy_root = output / "third_party/brasier"
    legacy = read_json(legacy_root / "CORA_PROVENANCE.json")
    for name, expected in legacy["files"].items():
        path = (legacy_root / name).resolve()
        if not path.is_relative_to(legacy_root) or not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Derived BRASIER provenance mismatch: {name}")
    return seal


def commands(output: Path, seeds, python: str) -> list[list[str]]:
    """List the frozen seed executions, followed by the frozen analysis."""
    seal = output / SEAL
    result = []
    for seed in seeds:
        result.append([python, str(output / "scripts/run_decision_probe_campaign.py"),
                       "--seal", str(seal), "--stage", "assessment", "--domain", "jaxnav",
                       "--seed", str(seed), "--output", str(output / f"units/jaxnav-{seed}")])
    result.append([python, str(output / "scripts/analyze_external_baseline_jaxnav.py"),
                   "--seal", str(seal), "--units", str(output / "units"),
                   "--output", str(output / "external-analysis.json")])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new working directory")
    parser.add_argument("--run", action="store_true", help="run all 200 seeds and the analysis")
    args = parser.parse_args()
    output = args.output.resolve()
    seal = prepare(output)
    print(f"Prepared and verified {len(seal['assessment_seeds'])} fixed JaxNav seeds in {output}.", flush=True)
    if not args.run:
        print("No simulations were started.")
        return
    env = os.environ.copy()
    env.pop("CORA_BRASIER_DIR", None)
    env["PYTHONPATH"] = os.pathsep.join((str(output / "src"), str(output / "third_party/JaxMARL")))
    env["JAX_PLATFORM_NAME"] = "cpu"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    for command in commands(output, seal["assessment_seeds"], sys.executable):
        subprocess.run(command, cwd=output, env=env, check=True)


if __name__ == "__main__":
    main()

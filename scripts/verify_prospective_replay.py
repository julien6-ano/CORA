#!/usr/bin/env python3
"""Check the derived prospective replay archive without running simulations."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = ROOT / "evidence" / "prospective-20261205"
SCIENTIFIC_FIELDS = ("scene_seeds", "access", "controlled", "jaxnav", "brasier",
                     "primary_analysis", "sample_size_basis")
SCIENTIFIC_SHA256 = "6edbceaa08b23d409a78d5e3940164ed84f1dde2e762466abb76a4cf94331de8"
CALIBRATION_CONTENT_SHA256 = "7d4a10c1666f4bfcaac385f7eddb482da216807e54a388d86d45e87a6a9cf9cc"
PYTHON_SOURCES_SHA256 = "c37c9ca59460944ed6b5e2619a573729d2c2a639a128c0aefd25c63d47d0b40c"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_digest(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _load_runner(archive: Path):
    path = archive / "scripts" / "run_prospective_campaign.py"
    spec = importlib.util.spec_from_file_location("cora_archived_prospective_runner", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load archived runner: {path}")
    module = importlib.util.module_from_spec(spec)
    old_bytecode, old_path = sys.dont_write_bytecode, sys.path[:]
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = old_bytecode
        sys.path[:] = old_path
    return module


def verify_archive(archive: Path) -> dict:
    """Verify sources, pilot, calibration and BRASIER pins without writing files.

    Call the archived runner up to its output-directory creation; intercept that
    step before it can create files or call either simulator.
    """
    archive = Path(archive).resolve()
    config_path = archive / "inputs" / "final_config.json"
    pilot_path = archive / "inputs" / "pilot_manifest.json"
    config = json.loads(config_path.read_text())
    if _canonical_digest({key: config[key] for key in SCIENTIFIC_FIELDS}) != SCIENTIFIC_SHA256:
        raise ValueError("Scientific protocol SHA-256 mismatch")
    python_sources = {key: value for key, value in config["final_source_sha256"].items()
                      if key.endswith(".py")}
    if _canonical_digest(python_sources) != PYTHON_SOURCES_SHA256:
        raise ValueError("Archived Python source list SHA-256 mismatch")
    calibration = config["secondary_calibration"]
    original_calibration = {key: value for key, value in calibration.items()
                            if key not in ("pilot_manifest_sha256", "calibration_sha256")}
    if _canonical_digest(original_calibration) != CALIBRATION_CONTENT_SHA256:
        raise ValueError("Exploratory calibration content SHA-256 mismatch")
    body = {key: value for key, value in calibration.items() if key != "calibration_sha256"}
    digest = _canonical_digest(body)
    if calibration.get("calibration_sha256") != digest:
        raise ValueError("Exploratory calibration SHA-256 mismatch")
    if config["pilot_provenance"]["manifest_sha256"] != _digest(pilot_path):
        raise ValueError("Pilot provenance SHA-256 mismatch")
    brasier = archive / "third_party" / "brasier"
    provenance = json.loads((brasier / "CORA_PROVENANCE.json").read_text())
    for name, expected in provenance["files"].items():
        file = (brasier / name).resolve()
        if not file.is_relative_to(brasier) or _digest(file) != expected:
            raise ValueError(f"BRASIER provenance SHA-256 mismatch: {name}")

    runner = _load_runner(archive)
    destination = archive / "__preflight_no_output__"

    class PreflightComplete(Exception):
        pass

    def stop_before_output(path, *args, **kwargs):
        if path != destination:
            raise AssertionError(f"Unexpected directory creation: {path}")
        raise PreflightComplete

    try:
        with patch.object(Path, "mkdir", stop_before_output):
            runner.run(config_path, destination, pilot_path)
    except PreflightComplete:
        pass
    else:
        raise RuntimeError("Runner did not stop at the pre-simulation checkpoint")
    return {"status": "ok", "source_files": len(config["final_source_sha256"]),
            "scenes": len(config["scene_seeds"]), "pilot_manifest_sha256": _digest(pilot_path),
            "calibration_sha256": digest, "simulations_run": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    args = parser.parse_args()
    print(json.dumps(verify_archive(args.archive), indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Validate the derived JaxNav study archive without running simulations."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = ROOT / "evidence" / "jaxnav-deep-20261205"
FINAL_PROTOCOL_SHA256 = "85e2979bc96c7d18bf621d6f3b213a70ac0acb4ae3876d137ab414aa79c6a37e"
CAL_PROTOCOL_SHA256 = "02983194afe2660fc807d3a87c2dbf3841f377d47433d83e7f4afaa5c4c9ea00"
FINAL_SCIENCE_SHA256 = "56b8ccebd1c051d14e58f2ddb1e4b7da97011893272615e8aa8836721b98b6e6"
PYTHON_SOURCES_SHA256 = "425c021ff3ea6c34194892d4e5abd89ca93359e7803bb610875c4adc775fb237"
CAL_SEEDS_SHA256 = "65d209185d552f39c12588104bd67e25f5ad408c802c6b09eedaf3177f5f7777"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def verify_archive(archive: Path) -> dict:
    archive = Path(archive).resolve()
    configs = archive / "configs"
    final_path = configs / "jaxnav_deep_final_seal.json"
    cal_path = configs / "jaxnav_deep_calibration_seal.json"
    pre_path = configs / "jaxnav_deep_precalibration.json"
    final, cal, pre = (json.loads(path.read_text()) for path in (final_path, cal_path, pre_path))
    final_fields = ("assessment_seeds", "assessment_seeds_by_domain", "calibration_bounds", "primary_family_size")
    if canonical({k: final[k] for k in final_fields}) != FINAL_SCIENCE_SHA256:
        raise ValueError("Final seeds or calibration bounds differ from the historical protocol")
    if canonical({k: cal[k] for k in ("assessment_seeds", "assessment_seeds_by_domain")}) != CAL_SEEDS_SHA256:
        raise ValueError("Calibration seeds differ from the historical protocol")
    py_sources = {k: v for k, v in final["source_hashes"].items() if k.endswith(".py")}
    if canonical(py_sources) != PYTHON_SOURCES_SHA256:
        raise ValueError("Historical Python source list differs")
    if final["source_hashes"] != cal["source_hashes"] or final["source_hashes"] != pre["source_hashes"]:
        raise ValueError("Derived source maps disagree")
    fixed_sources = ("scripts/run_decision_probe_campaign.py", "configs/decision_probe_plans_v2.json",
                     "scripts/generate_icaps_conditioned_values.py", "scripts/run_jaxnav_probe_rollouts.py",
                     "scripts/freeze_decision_probe_execution.py", "pyproject.toml", "requirements-lock.txt",
                     "third_party/brasier/pyproject.toml")
    actual_names = set(fixed_sources)
    for folder in ("src/cora", "third_party/JaxMARL/jaxmarl", "third_party/brasier/src"):
        actual_names.update(str(path.relative_to(archive)) for path in (archive / folder).rglob("*.py"))
    if actual_names != set(final["source_hashes"]):
        raise ValueError("Scientific source paths differ from the sealed runner inputs")
    for name, expected in final["source_hashes"].items():
        path = (archive / name).resolve()
        if not path.is_relative_to(archive) or digest(path) != expected:
            raise ValueError(f"Scientific source mismatch: {name}")
    if pre["source_protocol_sha256"] != digest(configs / "decision_probe_plans_v2.json"):
        raise ValueError("Precalibration design mismatch")
    if digest(configs / "jaxnav_deep_final_protocol.json") != FINAL_PROTOCOL_SHA256:
        raise ValueError("Final protocol differs from its historical file")
    if digest(configs / "jaxnav_deep_calibration_protocol.json") != CAL_PROTOCOL_SHA256:
        raise ValueError("Calibration protocol differs from its historical file")
    if final["protocol_sha256"] != FINAL_PROTOCOL_SHA256 or cal["protocol_sha256"] != CAL_PROTOCOL_SHA256:
        raise ValueError("Protocol seal mismatch")
    if pre["protocol_sha256"] != CAL_PROTOCOL_SHA256:
        raise ValueError("Precalibration protocol seal mismatch")
    if final["precalibration_sha256"] != digest(pre_path) or final["calibration_seal_sha256"] != digest(cal_path):
        raise ValueError("Derived calibration seal mismatch")
    for key, name in (("primary_analysis_sha256", "report_jaxnav_deep_campaign.py"),
                      ("deep_freezer_sha256", "freeze_jaxnav_deep_campaign.py"),
                      ("analysis_sha256", "report_decision_probe_campaign.py"),
                      ("freezer_sha256", "freeze_decision_probe_assessment.py")):
        if digest(archive / "scripts" / name) != final[key]:
            raise ValueError(f"Historical analysis or freezer mismatch: {name}")
    brasier = archive / "third_party" / "brasier"
    provenance = json.loads((brasier / "CORA_PROVENANCE.json").read_text())
    for name, expected in provenance["files"].items():
        path = (brasier / name).resolve()
        if not path.is_relative_to(brasier) or digest(path) != expected:
            raise ValueError(f"BRASIER provenance mismatch: {name}")
    return {"status": "ok", "source_files": len(final["source_hashes"]),
            "final_scenes": len(final["assessment_seeds"]),
            "calibration_scenes": len(cal["assessment_seeds"]), "simulations_run": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    args = parser.parse_args()
    print(json.dumps(verify_archive(args.archive), indent=2))


if __name__ == "__main__":
    main()

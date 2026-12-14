#!/usr/bin/env python3
"""Validate the derived BRASIER external cohort archive without simulations."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = ROOT / "evidence" / "brasier-external-20261205"
SCIENCE_SHA256 = "6daa6cb7043cebdfe0ca53cda3a8f8318ed7c38696eb9504430f04d18a475acb"
SOURCE_MAP_SHA256 = "25c327e36e082eb80d927a7faa0814d4bd29f2812195a245f675f5b5c3db7bbd"
HISTORICAL_SEAL_SHA256 = "8786d9ef5c202e506e1f857530ca76ec8bd527f89310436bd8e8d5c78b3d65fb"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def verify_archive(archive: Path) -> dict:
    archive = Path(archive).resolve()
    protocol = json.loads((archive / "configs" / "brasier_external_cohort_v1_seal.json").read_text())
    if canonical({k: protocol[k] for k in ("purpose", "seeds", "seed_exclusion", "design")}) != SCIENCE_SHA256:
        raise ValueError("Historical scientific protocol differs")
    if canonical(protocol["sources_sha256"]) != SOURCE_MAP_SHA256:
        raise ValueError("Derived source map differs")
    meta = protocol.get("derived_replay", {})
    if (meta.get("historical_protocol_sha256") != HISTORICAL_SEAL_SHA256 or
            meta.get("status") != "created after the historical study, not a prospective preregistration"):
        raise ValueError("Derived protocol provenance differs")
    expected_paths = {name for name in protocol["sources_sha256"] if name.endswith(".py") and
                      name.startswith(("src/cora/", "third_party/JaxMARL/jaxmarl/", "third_party/brasier/src/"))}
    actual_paths = set()
    for folder in ("src/cora", "third_party/JaxMARL/jaxmarl", "third_party/brasier/src"):
        actual_paths.update(str(path.relative_to(archive)) for path in (archive / folder).rglob("*.py"))
    if actual_paths != expected_paths:
        raise ValueError("Scientific Python source paths differ")
    for name, expected in protocol["sources_sha256"].items():
        path = (archive / name).resolve()
        if not path.is_relative_to(archive) or digest(path) != expected:
            raise ValueError(f"Scientific source mismatch: {name}")
    brasier = archive / "third_party" / "brasier"
    provenance = json.loads((brasier / "CORA_PROVENANCE.json").read_text())
    for name, expected in provenance["files"].items():
        path = (brasier / name).resolve()
        if not path.is_relative_to(brasier) or digest(path) != expected:
            raise ValueError(f"BRASIER provenance mismatch: {name}")
    seeds = protocol["seeds"]
    return {"status": "ok", "source_files": len(protocol["sources_sha256"]),
            "territories": {k: len(v) for k, v in seeds.items()}, "simulations_run": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    args = parser.parse_args()
    print(json.dumps(verify_archive(args.archive), indent=2))


if __name__ == "__main__":
    main()

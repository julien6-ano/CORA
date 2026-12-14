#!/usr/bin/env python3
"""Compare two regenerated simulator units with recorded reference units.

This compares returns and BRASIER episode banks, not wall time or bitwise
identity. The candidate must have the prospective campaign directory layout.
It does not run either simulator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = ROOT / "evidence/prospective-reference"
JAXNAV = Path("jaxnav_raw/isolated_2/seed_1684986256")
BRASIER = Path("brasier/forecast_day/1684986256/full")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def checked_jaxnav(folder: Path) -> dict:
    seal = read_json(folder / "COMPLETED.json")
    if seal.get("format") != "cora-conditioned-native-v1":
        raise ValueError(f"Invalid JaxNav scene seal: {folder}")
    files = seal.get("files", {})
    if not isinstance(files, dict) or "values.json" not in files:
        raise ValueError(f"JaxNav values are not sealed: {folder}")
    for relative, expected in files.items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unsafe path in JaxNav seal: {relative}")
        source = folder / path
        if source.is_symlink() or not source.is_file() or digest(source) != expected:
            raise ValueError(f"Missing or altered JaxNav artifact: {source}")
    values = read_json(folder / "values.json")
    for key in ("scene", "blocks", "seed", "role", "fingerprint"):
        if values.get(key) != seal.get(key):
            raise ValueError(f"JaxNav values and seal disagree on {key}")
    return values


def checked_brasier(folder: Path) -> tuple[dict, dict[str, np.ndarray]]:
    scene = read_json(folder / "scene.json")
    bank = folder / "raw_banks.npz"
    if scene.get("metadata", {}).get("raw_banks_sha256") != digest(bank):
        raise ValueError(f"BRASIER scene and bank hashes disagree: {folder}")
    with np.load(bank, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    return scene, arrays


def compare_numeric(name: str, actual, expected, *, atol: float, rtol: float) -> None:
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape:
        raise ValueError(f"{name} has shape {actual.shape}, expected {expected.shape}")
    if actual.dtype.kind not in "biuf" or expected.dtype.kind not in "biuf":
        raise ValueError(f"{name} is not a real numeric array")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError(f"{name} contains non-finite numbers")
    if (actual.dtype.kind in "biu") != (expected.dtype.kind in "biu"):
        raise ValueError(f"{name} has a different integer/float type")
    if actual.dtype.kind in "biu" and expected.dtype.kind in "biu":
        matches = np.array_equal(actual, expected)
    else:
        matches = np.allclose(actual, expected, atol=atol, rtol=rtol)
    if not matches:
        raise ValueError(f"{name} differs from the reference")


def verify(reference: Path, candidate: Path, *, atol=1e-6, rtol=1e-6) -> None:
    if not np.isfinite(atol) or not np.isfinite(rtol) or atol < 0 or rtol < 0:
        raise ValueError("Tolerances must be finite and nonnegative")
    reference, candidate = Path(reference), Path(candidate)
    expected = checked_jaxnav(reference / JAXNAV)
    actual = checked_jaxnav(candidate / JAXNAV)
    for key in ("format", "blocks", "scene", "seed", "states"):
        if actual.get(key) != expected.get(key):
            raise ValueError(f"JaxNav {key} differs from the reference")
    for key in ("values", "costs"):
        compare_numeric("JaxNav " + key, actual[key], expected[key], atol=atol, rtol=rtol)

    expected_scene, expected_arrays = checked_brasier(reference / BRASIER)
    actual_scene, actual_arrays = checked_brasier(candidate / BRASIER)
    for key in ("format", "domain", "context", "scene_seed", "states", "baseline", "accessible",
                "targets", "experiments", "structural_bound"):
        if actual_scene.get(key) != expected_scene.get(key):
            raise ValueError(f"BRASIER {key} differs from the reference")
    for key in ("access", "horizon", "gamma", "observation_counts", "episode_counts"):
        if actual_scene["metadata"].get(key) != expected_scene["metadata"].get(key):
            raise ValueError(f"BRASIER {key} differs from the reference")
    if actual_scene.get("seeds") != expected_scene.get("seeds"):
        raise ValueError("BRASIER episode seeds differ from the reference")
    if actual_arrays.keys() != expected_arrays.keys():
        raise ValueError("BRASIER bank fields differ from the reference")
    for key in expected_arrays:
        compare_numeric("BRASIER " + key, actual_arrays[key], expected_arrays[key], atol=atol, rtol=rtol)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="candidate campaign directory")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=1e-6)
    args = parser.parse_args()
    verify(args.reference, args.run, atol=args.atol, rtol=args.rtol)
    print(f"Both recorded units match (atol={args.atol:g}, rtol={args.rtol:g}).")


if __name__ == "__main__":
    main()

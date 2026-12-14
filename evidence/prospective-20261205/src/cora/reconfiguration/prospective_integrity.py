"""Verify pilot artifacts against the completed run's recorded hashes."""
from __future__ import annotations

import hashlib
from pathlib import Path


def verify_pilot_artifact(root, manifest, path):
    root, path = Path(root).resolve(), Path(path)
    resolved = path.resolve()
    if not resolved.is_relative_to(root) or not path.is_file():
        raise ValueError("Pilot artifact must be a file inside the pilot directory")
    relative = str(resolved.relative_to(root))
    artifacts = manifest.get("artifacts_sha256")
    if not isinstance(artifacts, dict) or relative not in artifacts:
        raise ValueError(f"Completed pilot manifest lacks the required artifact hash: {relative}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != artifacts[relative]:
        raise ValueError(f"Pilot artifact hash mismatch: {relative}")
    return actual

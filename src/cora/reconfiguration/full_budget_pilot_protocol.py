"""Frozen, development-only native pilot protocol and independent episode keys."""
from __future__ import annotations

import hashlib
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

FORMAT = "cora-full-budget-native-pilot-v1"
METHODS = ("cora", "best_observed", "uniform_tabular", "status_quo")
PHASES = ("development", "calibration", "decision", "reference")
ROOT = Path(__file__).resolve().parents[3]


def episode_keys(scene_seed, domain, phase, count):
    if domain not in ("jaxnav", "brasier") or phase not in PHASES:
        raise ValueError("Invalid domain or phase")
    if type(scene_seed) is not int or scene_seed < 0 or type(count) is not int or count < 0:
        raise ValueError("Invalid seed or count")
    return [int.from_bytes(hashlib.sha256(
        f"{FORMAT}/{domain}/{scene_seed}/{phase}/{step}".encode()).digest()[:4], "big")
        for step in range(count)]


def validate_episode_partitions(*, decision, reference, calibration=()):
    """Reject duplicate or intersecting keys in the *complete* supplied banks.

    This verifies the enumerated keys, not whether the caller has actually
    supplied every key an external evaluator will later consume.
    """
    partitions = {"decision": decision, "reference": reference, "calibration": calibration}
    for name, keys in partitions.items():
        if not isinstance(keys, (list, tuple)) or any(type(k) is not int or not 0 <= k < 2**32 for k in keys):
            raise ValueError(f"Invalid {name} episode keys")
        if len(set(keys)) != len(keys):
            raise ValueError(f"Duplicate {name} episode keys")
    names = list(partitions)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            if set(partitions[first]).intersection(partitions[second]):
                raise ValueError(f"{first} and {second} episode keys overlap")
    return True


def validate_protocol(protocol):
    if protocol.get("format") != FORMAT or protocol.get("stage") != "development pilot":
        raise ValueError("Expected a development pilot protocol")
    if protocol.get("methods") != list(METHODS):
        raise ValueError("Methods must be frozen before pilot observations")
    if type(protocol.get("horizon")) is not int or protocol["horizon"] < 1:
        raise ValueError("Positive horizon required")
    if protocol.get("data_budget") != {"episodes": 2, "steps": 2 * protocol["horizon"]}:
        raise ValueError("Pilot budget must charge two complete episodes")
    if protocol.get("structural_bound") != .5 or protocol.get("calibration_episodes") != 0:
        raise ValueError("This pilot uses the fixed support-based H3 bound without calibration data")
    if protocol.get("contexts") != {"jaxnav": "isolated", "brasier": "forecast_day"}:
        raise ValueError("Both simulator contexts must be fixed in advance")
    seeds = protocol.get("scene_seeds")
    if not isinstance(seeds, dict) or set(seeds) != {"jaxnav", "brasier"}:
        raise ValueError("Both simulator seeds must be declared")
    if any(type(s) is not int or not 0 <= s < 2**31 for s in seeds.values()):
        raise ValueError("Valid integer scene seeds required")
    if len(set(seeds.values())) != len(seeds):
        raise ValueError("Simulator scene seeds must differ")
    for domain, seed in seeds.items():
        keys = sum((episode_keys(seed, domain, phase, 8) for phase in PHASES), [])
        if len(set(keys)) != len(keys):
            raise ValueError("Episode key collision between partitions")
    return True


def source_hashes():
    """Hash the runner and physical dependencies before any outcomes exist."""
    sources = [ROOT / "scripts/prospective_complete_budget_pilot.py",
               ROOT / "requirements-lock.txt", ROOT / "pyproject.toml"]
    for directory in ("src/cora", "third_party/brasier/src", "third_party/JaxMARL/jaxmarl"):
        sources.extend((ROOT / directory).rglob("*.py"))
    sources.extend([ROOT / "third_party/brasier/CORA_PROVENANCE.json"])
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(set(sources))}


def assert_new_seeds(seeds, workspace=ROOT):
    """Search local text, paths, and labelled numeric seed/key arrays.

    This covers known local archives only. Unlabelled binary arrays, compressed
    tarballs and remote workspaces are not exhausted by this search.
    """
    seeds = tuple(seeds)
    roots = [str(workspace / p) for p in ("configs", "outputs", "experiments")
             if (workspace / p).is_dir()]
    if not roots:
        return
    command = ["rg", "-l", "--fixed-strings", "--no-ignore", "--hidden"]
    for extension in ("json", "jsonl", "csv", "tsv", "yaml", "yml", "toml", "txt", "log"):
        command.extend(("--glob", f"*.{extension}"))
    for seed in seeds:
        command.extend(("-e", str(seed)))
    result = subprocess.run(command + roots, capture_output=True, text=True, check=False)
    if result.returncode not in (0, 1):
        raise RuntimeError("Cannot verify local seed freshness: " + result.stderr)
    if result.returncode == 0:
        raise ValueError("A candidate seed appears in a prior text archive: " + result.stdout[:1000])

    paths = []
    for root in roots:
        for path in Path(root).rglob("*"):
            if any(str(seed) in str(path.relative_to(root)) for seed in seeds):
                raise ValueError("A candidate seed appears in an archived path: " + str(path))
            if path.is_file() and (path.suffix == ".npz" or
                    (path.suffix == ".npy" and any(t in path.name.lower() for t in ("seed", "key", "rng")))):
                paths.append(path)

    def check_array(array, path, name):
        if array.dtype.kind in "iu":
            if np.isin(array, seeds).any():
                raise ValueError(f"A candidate seed appears in {path}:{name}")
        elif array.dtype.kind in "US":
            if np.isin(array, [str(s) for s in seeds]).any():
                raise ValueError(f"A candidate seed appears in {path}:{name}")
        else:
            raise ValueError(f"Cannot inspect seed/key array {path}:{name} with dtype {array.dtype}")

    def inspect(path):
        try:
            if path.suffix == ".npy":
                check_array(np.load(path, allow_pickle=False, mmap_mode="r"), path, path.name)
                return
            with zipfile.ZipFile(path) as archive:
                names = [name[:-4] for name in archive.namelist() if name.endswith(".npy") and
                         any(token in name.lower() for token in ("seed", "key", "rng"))]
            if names:
                with np.load(path, allow_pickle=False) as archive:
                    for name in names:
                        check_array(archive[name], path, name)
        except (OSError, EOFError, zipfile.BadZipFile) as error:
            raise ValueError(f"Cannot inspect archived array {path}: {error}") from error

    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(inspect, paths):
            pass

"""Reconstruct paired calibration returns from individually sealed episodes.

This verifies the recorded organization, assignment, initial PRNG key, reward
trace and episode seal against an explicit scene description and expected key
list. It does not authenticate the producer or prove that the simulator,
normalization, controller, clocks, random streams, or scene law are valid.
Only development evidence is produced; these checks do not authorize a
certificate or establish independent preregistration.
"""
from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path

import numpy as np

from cora.server.storage import digest, read_json, safe_relative, verify_unit


def _uint32(value, name):
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError(f"{name} must be a uint32 integer")
    return value


def _episode_folder(root, relative):
    path = root / safe_relative(relative)
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_dir():
        raise ValueError("Episode directory must be inside the declared trace root")
    if any((root / Path(*path.relative_to(root).parts[:i])).is_symlink()
           for i in range(1, len(path.relative_to(root).parts) + 1)):
        raise ValueError("Symlinked episode paths are not accepted")
    return resolved


@lru_cache(maxsize=16384)
def _expected_initial_key(domain, seed):
    # JaxNav records the provided key; BRASIER records its first split key.
    import jax
    key = jax.random.PRNGKey(np.uint32(seed))
    if domain == "brasier":
        key, _ = jax.random.split(key)
    return tuple(map(int, np.asarray(key, dtype=np.uint32)))


def _recorded_return(folder, index, horizon, gamma):
    if not isinstance(index, dict) or index.get("complete") is not True or index.get("recorded_steps") != horizon:
        raise ValueError("Episode chunks must be complete and cover the horizon")
    chunks = index.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("A nonempty episode chunk index is required")
    position = 0
    for chunk in chunks:
        if not isinstance(chunk, dict) or type(chunk.get("start")) is not int or chunk["start"] != position:
            raise ValueError("Episode chunks must be contiguous and ordered")
        steps = chunk.get("steps")
        if type(steps) is not int or steps < 1:
            raise ValueError("Episode chunk step count must be positive")
        path = folder / safe_relative(chunk.get("file", ""))
        if path.is_symlink() or digest(path) != chunk.get("sha256"):
            raise ValueError("Episode chunk digest mismatch")
        for ref in chunk.get("constants", {}).values():
            safe_relative(ref["file"])
        position += steps
    if position != horizon:
        raise ValueError("Episode chunks do not cover the declared horizon")
    total = 0.
    for chunk in chunks:
        start, expected_steps = chunk["start"], chunk["steps"]
        with np.load(folder / chunk["file"], allow_pickle=False) as archive:
            if "['mean_reward']" in archive:
                rewards = np.asarray(archive["['mean_reward']"], dtype=float)
            else:
                ref = chunk.get("constants", {}).get("['mean_reward']")
                if not isinstance(ref, dict) or set(ref) != {"file", "key"}:
                    raise ValueError("Episode reward trace is missing")
                with np.load(folder / safe_relative(ref["file"]), allow_pickle=False) as constants:
                    rewards = np.broadcast_to(np.asarray(constants[ref["key"]], dtype=float), (expected_steps,))
        if rewards.shape != (expected_steps,) or not np.isfinite(rewards).all():
            raise ValueError("Episode reward trace is missing, malformed or nonfinite")
        total += float(rewards @ (gamma ** np.arange(start, start + expected_steps)))
    return total


def reconstruct_paired_bank(trace_root, scene, episode_keys, episodes):
    """Return an ordered bank derived from a complete Cartesian episode set.

    ``scene`` is a public metadata dictionary with domain, context, seed,
    horizon, gamma, return_range, states, assignments, features and baseline.
    ``episodes`` contains dictionaries with organization_index, episode_key,
    relative path and the expected SHA-256 of that episode's COMPLETED.json.
    A different externally sealed source should supply those expected digests.
    Returned counts are recorded horizon steps, not elapsed time or GPU use.
    """
    root = Path(trace_root).resolve(strict=True)
    if not root.is_dir() or not isinstance(scene, dict):
        raise ValueError("A trace root and public scene are required")
    domain = scene.get("domain")
    if domain not in {"jaxnav", "brasier"} or not isinstance(scene.get("context"), str) or not scene["context"]:
        raise ValueError("A supported domain and context are required")
    seed = _uint32(scene.get("scene_seed"), "scene seed")
    horizon = scene.get("horizon")
    gamma = scene.get("gamma")
    if type(horizon) is not int or horizon < 1 or isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or not math.isfinite(gamma) or not 0 < gamma <= 1:
        raise ValueError("Invalid horizon or discount")
    limits = scene.get("return_range")
    if not isinstance(limits, list) or len(limits) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in limits) or limits[0] >= limits[1]:
        raise ValueError("A finite increasing normalization range is required")
    states, assignments = scene.get("states"), scene.get("assignments")
    features, baseline = np.asarray(scene.get("features"), dtype=float), scene.get("baseline")
    if (not isinstance(states, list) or not states or not isinstance(assignments, list) or len(assignments) != len(states)
            or any(not isinstance(s, list) for s in states) or any(not isinstance(a, list) for a in assignments)
            or len({tuple(s) for s in states}) != len(states) or features.ndim != 2 or features.shape[0] != len(states)
            or not features.shape[1] or not np.isfinite(features).all() or type(baseline) is not int or not 0 <= baseline < len(states)):
        raise ValueError("Invalid public catalogue or features")
    keys = tuple(_uint32(k, "episode key") for k in episode_keys)
    if len(keys) < 2 or len(set(keys)) != len(keys):
        raise ValueError("At least two unique paired episode keys are required")
    if not isinstance(episodes, list):
        raise ValueError("Episode index must be a list")
    by_pair = {}
    paths = set()
    for item in episodes:
        if not isinstance(item, dict) or set(item) != {"organization_index", "episode_key", "path", "seal_sha256"}:
            raise ValueError("Each episode must declare its organization, key, path and seal digest")
        org, key = item["organization_index"], _uint32(item["episode_key"], "episode key")
        if type(org) is not int or not 0 <= org < len(states) or key not in keys or (org, key) in by_pair:
            raise ValueError("Duplicate, unexpected or invalid organization-key pair")
        folder = _episode_folder(root, item["path"])
        if folder in paths:
            raise ValueError("An episode directory cannot be reused")
        paths.add(folder)
        seal_path = folder / "COMPLETED.json"
        expected_hash = item["seal_sha256"]
        if not isinstance(expected_hash, str) or len(expected_hash) != 64 or digest(seal_path) != expected_hash:
            raise ValueError("Episode seal digest mismatch")
        summary = verify_unit(folder)
        episode = read_json(folder / "episode.json")
        metadata = episode.get("metadata")
        expected_meta = {"phase": "calibration", "organization_index": org, "local_states": states[org],
                         "assignments": assignments[org], "instance_seed": seed, "domain": domain}
        if metadata != expected_meta or summary.get("metadata") != expected_meta:
            raise ValueError("Episode organization, assignment, phase or scene mismatch")
        if episode.get("horizon") != horizon or episode.get("gamma") != gamma or summary.get("steps") != horizon:
            raise ValueError("Episode horizon, discount or step count mismatch")
        if episode.get("initial_prng_key") != list(_expected_initial_key(domain, key)):
            raise ValueError("Episode initial PRNG key mismatch")
        # Metadata alone cannot establish that the controller actually started
        # from the recorded organization. Verify the sealed initial state too.
        initial_path = folder / "initial.npz"
        if not initial_path.is_file() or initial_path.is_symlink():
            raise ValueError("Sealed initial state is missing")
        with np.load(initial_path, allow_pickle=False) as initial:
            if domain == "jaxnav":
                if ".organization.assignments" not in initial:
                    raise ValueError("Initial state organization assignments are missing")
                initial_assignments = np.asarray(initial[".organization.assignments"])
            else:
                if ".drone_mission" not in initial or ".ff_mission" not in initial:
                    raise ValueError("Initial state organization assignments are missing")
                initial_assignments = np.concatenate((np.asarray(initial[".drone_mission"]),
                                                      np.asarray(initial[".ff_mission"])))
        if not np.array_equal(initial_assignments, np.asarray(assignments[org])):
            raise ValueError("Initial state assignments differ from the declared organization")
        raw_return = _recorded_return(folder, read_json(folder / "chunks.json"), horizon, gamma)
        if digest(seal_path) != expected_hash or verify_unit(folder) != summary:
            raise ValueError("Episode changed while its reward trace was read")
        recorded = summary.get("return")
        if (isinstance(recorded, bool) or not isinstance(recorded, (float, int)) or not math.isfinite(recorded)
                or not math.isclose(raw_return, recorded, rel_tol=1e-10, abs_tol=1e-10)):
            raise ValueError("Recorded summary return differs from sealed reward trace")
        value = (raw_return - limits[0]) / (limits[1] - limits[0])
        if not 0 <= value <= 1:
            raise ValueError("Normalized return lies outside the declared support")
        by_pair[(org, key)] = (value, expected_hash)
    if len(by_pair) != len(states) * len(keys):
        raise ValueError("Every organization must have one episode for each paired key")
    returns = np.asarray([[by_pair[(i, key)][0] for key in keys] for i in range(len(states))])
    return {"returns": returns, "episode_keys": np.asarray(keys, dtype=np.uint32),
            "step_counts": np.full(returns.shape, horizon, dtype=np.int64),
            "episodes": int(returns.size), "steps": int(returns.size * horizon),
            "episode_seal_sha256": [[by_pair[(i, key)][1] for key in keys] for i in range(len(states))],
            "verified_alignment_scope": "sealed trace identity and reward consistency only",
            "paired_alignment_verified": True, "physical_support_verified": False,
            "normalization_and_context_verified": False,
            "controller_reward_gamma_simulator_distribution_verified": False,
            "bound_verified": False, "confirmatory_use_authorized": False,
            "cost_complete": False}

"""Build marginal H3 calibration evidence from sealed paired episode banks.

Each scene supplies a metadata JSON, a paired-return NPZ, and a collection trace
JSON. This module recomputes score bounds and resource counts from those inputs.
It checks fingerprints and identifiers, not physical provenance, iid sampling,
exchangeability, support proofs or the honesty of recorded process clocks.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from .full_budget_pilot_protocol import episode_keys, validate_episode_partitions
from .isolated_budget import NORMALIZATION, catalogue_fingerprint, validate_reference_keys
from .paired_h3 import calibrate_paired_scene_scores
from .calibration_trace_bank import reconstruct_paired_bank


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _read_json(path):
    raw = path.read_bytes()
    try:
        value = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as error:
        raise ValueError(f"Invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value, _sha(raw)


def _safe_file(root, relative):
    if not isinstance(relative, str) or not relative:
        raise ValueError("An input file path is required")
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("Calibration files must be inside the input directory")
    return path


def _scene_record(root, item, evaluation):
    if not isinstance(item, dict) or set(item) != {"metadata", "bank", "trace"}:
        raise ValueError("Each scene must declare metadata, bank and trace paths")
    metadata_path, bank_path, trace_path = (_safe_file(root, item[k]) for k in ("metadata", "bank", "trace"))
    metadata, metadata_hash = _read_json(metadata_path)
    trace, trace_hash = _read_json(trace_path)
    bank_bytes = bank_path.read_bytes()
    bank_hash = _sha(bank_bytes)
    if (metadata.get("format") != "cora-calibration-scene-v1"
            or trace.get("format") != "cora-calibration-collection-trace-v1"):
        raise ValueError("Unsupported calibration scene or trace format")
    for key in ("domain", "context", "horizon"):
        if metadata.get(key) != evaluation[key] or trace.get(key) != metadata.get(key):
            raise ValueError(f"Calibration {key} mismatch")
    if metadata.get("normalization") != NORMALIZATION or trace.get("normalization") != NORMALIZATION:
        raise ValueError("Calibration normalization mismatch")
    seed = metadata.get("scene_seed")
    if type(seed) is not int or seed < 0 or trace.get("scene_seed") != seed:
        raise ValueError("Invalid calibration scene seed")
    if trace.get("bank_sha256") != bank_hash or metadata.get("bank_sha256") != bank_hash:
        raise ValueError("Calibration bank digest mismatch")
    if metadata.get("trace_sha256") != trace_hash:
        raise ValueError("Calibration trace digest mismatch")
    states, features, baseline = metadata.get("states"), metadata.get("features"), metadata.get("baseline")
    x = np.asarray(features, dtype=float)
    if (not isinstance(states, list) or x.ndim != 2 or not x.size or len(states) != len(x)
            or not np.isfinite(x).all() or type(baseline) is not int or not 0 <= baseline < len(x)
            or len({tuple(s) for s in states}) != len(states)):
        raise ValueError("Invalid calibration catalogue, features, or baseline")
    fingerprint = catalogue_fingerprint(SimpleNamespace(states=states, features=x, baseline=baseline))
    if metadata.get("catalogue_fingerprint") != fingerprint:
        raise ValueError("Calibration catalogue fingerprint mismatch")
    # Analyze the same bytes whose digest was checked, avoiding a file change
    # between hashing and array loading.
    with np.load(io.BytesIO(bank_bytes), allow_pickle=False) as bank:
        if set(bank.files) != {"returns", "episode_keys", "step_counts"}:
            raise ValueError("A calibration-only paired bank is required")
        returns = np.asarray(bank["returns"], dtype=float)
        keys = bank["episode_keys"]
        steps = bank["step_counts"]
    if returns.ndim != 2 or returns.shape[0] != len(x) or returns.shape[1] < 2:
        raise ValueError("A complete catalogue and at least two paired episodes are required")
    if not np.isfinite(returns).all() or np.any((returns < 0) | (returns > 1)):
        raise ValueError("Calibration returns must lie in the declared [0,1] support")
    if (keys.ndim != 1 or len(keys) != returns.shape[1] or keys.dtype.kind not in "iu"
            or np.any(keys < 0) or np.any(keys >= 2**32) or len(set(map(int, keys))) != len(keys)):
        raise ValueError("Each paired column requires a unique uint32 episode key")
    if (steps.shape != returns.shape or steps.dtype.kind not in "iu" or np.any(steps < 1)
            or np.any(steps > metadata["horizon"])):
        raise ValueError("One valid executed-step count per organization-episode is required")
    alignment = False
    alignment_hash = None
    if "episode_index" in metadata or "episode_index_sha256" in metadata:
        index_path = _safe_file(root, metadata.get("episode_index"))
        episode_index, alignment_hash = _read_json(index_path)
        if metadata.get("episode_index_sha256") != alignment_hash:
            raise ValueError("Calibration episode index digest mismatch")
        if episode_index.get("format") != "cora-calibration-episode-index-v1":
            raise ValueError("Invalid calibration episode index")
        scene = episode_index.get("scene")
        if not isinstance(scene, dict):
            raise ValueError("Episode index must contain a public scene description")
        for field in ("domain", "context", "scene_seed", "horizon", "states", "features", "baseline"):
            if scene.get(field) != metadata.get(field):
                raise ValueError(f"Episode index {field} mismatch")
        rebuilt = reconstruct_paired_bank(root, scene, episode_index.get("episode_keys", []),
                                          episode_index.get("episodes"))
        if (not np.array_equal(rebuilt["episode_keys"], keys)
                or not np.array_equal(rebuilt["step_counts"], steps)
                or not np.array_equal(rebuilt["returns"], returns)):
            raise ValueError("Paired bank differs from its sealed episode traces")
        alignment = True
    times = ("wall_start_ns", "wall_end_ns", "cpu_start_ns", "cpu_end_ns")
    if any(type(trace.get(t)) is not int or trace[t] < 0 for t in times):
        raise ValueError("Raw collection clock counters are required")
    clock_id = trace.get("wall_clock_id")
    if not isinstance(clock_id, str) or not clock_id.strip():
        raise ValueError("A shared wall-clock and host/boot identity is required")
    wall = (trace["wall_end_ns"] - trace["wall_start_ns"]) / 1e9
    cpu = (trace["cpu_end_ns"] - trace["cpu_start_ns"]) / 1e9
    if wall <= 0 or cpu <= 0 or trace.get("status") != "complete":
        raise ValueError("The calibration collection trace must be complete with positive clock differences")
    return {"scene_seed": seed, "features": x, "baseline": baseline, "fingerprint": fingerprint,
            "returns": returns, "episode_keys": list(map(int, keys)),
            "episodes": int(returns.size), "steps": int(steps.sum()), "wall_seconds": wall,
            "cpu_seconds": cpu, "wall_clock_id": clock_id,
            "wall_start_ns": trace["wall_start_ns"], "wall_end_ns": trace["wall_end_ns"],
            "metadata_sha256": metadata_hash, "bank_sha256": bank_hash,
            "episode_index_sha256": alignment_hash, "paired_alignment_verified": alignment,
            "trace_sha256": trace_hash, "input_paths": dict(item)}


def build_calibration_manifest(input_path, evaluation, *, alpha_reference, alpha_conformal, method="bernstein"):
    """Derive a finite marginal H3 bound and its data/clock cost.

    ``evaluation`` describes the future decision scene and its entire declared
    reference-key bank; it contains no evaluation outcomes. Returns from each
    calibration scene must have all catalogue rows and paired iid columns.
    """
    analysis_wall_start, analysis_cpu_start = time.perf_counter(), time.process_time()
    input_path = Path(input_path).resolve(strict=True)
    index, index_hash = _read_json(input_path)
    if index.get("format") != "cora-calibration-input-v1" or not isinstance(index.get("scenes"), list):
        raise ValueError("Expected a calibration input index")
    for key in ("domain", "context", "horizon", "seed", "total_data_budget", "reference_keys"):
        if key not in evaluation:
            raise ValueError(f"Evaluation {key} must be declared")
    validate_reference_keys(evaluation, evaluation["reference_keys"], [])
    records = [_scene_record(input_path.parent, item, evaluation) for item in index["scenes"]]
    if not records:
        raise ValueError("At least one calibration scene is required")
    seeds = [r["scene_seed"] for r in records]
    if len(set(seeds)) != len(seeds) or evaluation["seed"] in seeds:
        raise ValueError("Calibration scenes must be unique and separate from the decision scene")
    first = records[0]
    if any(r["fingerprint"] != first["fingerprint"] for r in records):
        raise ValueError("Calibration catalogues, features and baselines must match")
    if any(r["wall_clock_id"] != first["wall_clock_id"] for r in records):
        raise ValueError("Calibration collection timestamps must share one wall clock")
    ordered = sorted(records, key=lambda r: r["wall_start_ns"])
    if any(left["wall_end_ns"] > right["wall_start_ns"] for left, right in zip(ordered, ordered[1:])):
        raise ValueError("Calibration collection traces overlap; cold-start wall time is not established")
    elapsed = (ordered[-1]["wall_end_ns"] - ordered[0]["wall_start_ns"]) / 1e9
    calibration_keys = sum((r["episode_keys"] for r in records), [])
    decision_keys = episode_keys(evaluation["seed"], evaluation["domain"], "decision",
                                 evaluation["total_data_budget"]["episodes"])
    validate_episode_partitions(decision=decision_keys, reference=evaluation["reference_keys"],
                                calibration=calibration_keys)
    analysis = calibrate_paired_scene_scores(first["features"], [str(s) for s in seeds],
        [r["returns"] for r in records], [str(evaluation["seed"])], baseline=first["baseline"],
        alpha_reference=alpha_reference, alpha_conformal=alpha_conformal, method=method)
    calibration = analysis["calibration"]
    if not math.isfinite(calibration.threshold):
        raise ValueError("Insufficient calibration scenes for a finite coverage quantile")
    analysis_wall = time.perf_counter() - analysis_wall_start
    analysis_cpu = time.process_time() - analysis_cpu_start
    return {"format": "cora-independent-calibration-v1", "domain": evaluation["domain"],
            "context": evaluation["context"], "horizon": evaluation["horizon"],
            "normalization": NORMALIZATION, "catalogue_fingerprint": first["fingerprint"],
            "structural_bound": calibration.threshold, "scene_seeds": seeds,
            "episode_keys": calibration_keys,
            "episode_key_usage": sum(([len(r["features"])] * len(r["episode_keys"]) for r in records), []),
            "catalogue_size": len(first["features"]),
            "paired_scene_keys": [{"scene_seed": r["scene_seed"], "keys": r["episode_keys"]} for r in records],
            "episodes": sum(r["episodes"] for r in records), "steps": sum(r["steps"] for r in records),
            "wall_seconds": elapsed + analysis_wall,
            "collection_wall_seconds_sum": sum(r["wall_seconds"] for r in records),
            "collection_wall_elapsed_seconds": elapsed,
            "analysis_wall_seconds": analysis_wall,
            "cpu_seconds": sum(r["cpu_seconds"] for r in records) + analysis_cpu,
            "collection_cpu_seconds_sum": sum(r["cpu_seconds"] for r in records),
            "analysis_cpu_seconds": analysis_cpu, "cost_complete": False,
            "bound_method": "paired simultaneous mean-difference bounds and split conformal upper quantile",
            "method": method, "alpha_reference": alpha_reference, "alpha_conformal": alpha_conformal,
            "nominal_marginal_failure_probability": alpha_reference + alpha_conformal,
            "bound_verified": False, "paired_alignment_verified": all(r["paired_alignment_verified"] for r in records),
            "normalization_and_context_verified": False, "physical_support_verified": False, "exchangeability_verified": False,
            "controller_reward_gamma_simulator_distribution_verified": False,
            "confirmatory_use_authorized": False,
            "calibration_rank": calibration.rank, "scene_count": calibration.n,
            "score_bounds": [{"scene_seed": r["scene_seed"], **s} for r, s in zip(records, analysis["scores"])],
            "input_index_sha256": index_hash,
            "sources": [{k: r[k] for k in ("scene_seed", "input_paths", "metadata_sha256", "bank_sha256", "trace_sha256", "episode_index_sha256", "paired_alignment_verified")} for r in records],
            "scope": "candidate bound only; marginal interpretation requires exchangeable scenes, [0,1] support, iid paired columns, independent calibration, correct row/key alignment, compatible controller/reward/gamma/simulator/distribution, honest clocks and solver accuracy; none verified; no per-scene or trajectory guarantee",
            "resource_scope": "collection elapsed plus measured analysis, not full elapsed cold-start; gaps before/after collection, startup, GPU and children unmeasured"}

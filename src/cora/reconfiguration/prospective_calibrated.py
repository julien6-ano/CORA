"""Exploratory BRASIER bounds fitted solely on a completed pilot.

This secondary analysis assumes, but does not establish, H3 and H4.  Neither
sample standard deviations nor a finite pilot residual prove uniform bounds.
A frozen calibration must exist before any final scene is evaluated.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from .prospective import evaluate, select, validate_scene
from .prospective_integrity import verify_pilot_artifact

_CALIBRATION_FORMAT = "cora-brasier-exploratory-calibration-v1"


def _hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _signature(scene):
    meta = scene["metadata"]
    # The conservative raw-return support may change with the territory;
    # all calibrated quantities live on the normalized [0,1] scale.
    return _digest({"domain": scene["domain"], "context": scene["context"],
                    "states": scene["states"], "features": scene["features"],
                    "horizon": meta["horizon"], "gamma": meta["gamma"],
                    "value_transform": meta["value_transform"]})


def _minimax_residual(features, means):
    x = np.asarray(features, dtype=float)
    y = np.asarray(means, dtype=float)
    k = x.shape[1]
    result = linprog(np.r_[np.zeros(k), 1.],
                     A_ub=np.vstack((np.c_[x, -np.ones(len(y))], np.c_[-x, -np.ones(len(y))])),
                     b_ub=np.r_[y, -y], bounds=[(None, None)]*k + [(0, None)], method="highs")
    if not result.success or result.x is None:
        raise ValueError(f"Minimax fit failed: {result.message}")
    residual = float(np.max(np.abs(y - x @ result.x[:k])))
    if not np.isfinite(residual):
        raise ValueError("Minimax fit produced a nonfinite residual")
    return residual


def calibrate_pilot(pilot_dir, *, access="full", delta=.05):
    """Fit frozen, exploratory bounds from a completed pilot's raw banks.

    Exhaustive reference episodes fit eta; separate full-access calibration
    episodes fit per-organization sample standard deviations.  Observation
    outcomes are not read. No final/test dataset is accepted by this API.
    """
    if access != "full":
        raise ValueError("Calibration requires full access to the pilot catalogue")
    if not isinstance(delta, (int, float)) or isinstance(delta, bool) or not 0 < delta < 1:
        raise ValueError("delta must lie strictly between zero and one")
    root = Path(pilot_dir).resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    cfg = manifest.get("config", {})
    if cfg.get("stage") != "pilot" or manifest.get("status") != "complete":
        raise ValueError("A completed pilot manifest is required")
    seeds = cfg.get("scene_seeds")
    contexts = cfg.get("brasier", {}).get("contexts")
    if (not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds)
            or any(type(s) is not int or s < 0 for s in seeds)
            or not isinstance(contexts, list) or not contexts or len(set(contexts)) != len(contexts)
            or any(c not in ("forecast_day", "open_season") for c in contexts)):
        raise ValueError("Pilot needs valid, unique territories and BRASIER contexts")
    per_context = {}
    sources = []
    pilot_episode_seeds = set()
    for context in contexts:
        records = []
        signatures = set()
        for seed in seeds:
            folder = root / "brasier" / context / str(seed) / access
            scene_path, bank_path = folder / "scene.json", folder / "raw_banks.npz"
            # Resolving and checking prevents a pilot manifest redirecting reads
            # to a final dataset via a path or symlink.
            if not scene_path.resolve().is_relative_to(root) or not bank_path.resolve().is_relative_to(root):
                raise ValueError("Pilot scene files must remain within the pilot directory")
            verify_pilot_artifact(root, manifest, scene_path)
            verify_pilot_artifact(root, manifest, bank_path)
            scene = json.loads(scene_path.read_text())
            validate_scene(scene)
            if scene["domain"] != "brasier" or scene["context"] != context or scene["scene_seed"] != seed or scene["metadata"].get("access") != access:
                raise ValueError("Pilot scene identity does not match manifest")
            if scene["metadata"].get("raw_banks_sha256") != _hash_file(bank_path):
                raise ValueError("Pilot raw bank SHA-256 mismatch")
            n = len(scene["states"])
            if len(scene["accessible"]) != n or set(scene["accessible"]) != set(range(n)):
                raise ValueError("Calibration requires all catalogue organizations")
            with np.load(bank_path, allow_pickle=False) as bank:
                ci = np.asarray(bank["calibration_indices"])
                ri = np.asarray(bank["reference_indices"])
                calibration = np.asarray(bank["calibration_normalized_return"], dtype=float)
                reference = np.asarray(bank["reference_normalized_return"], dtype=float)
            for name, ids, values in (("calibration", ci, calibration), ("reference", ri, reference)):
                if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
                        or len(ids) != n or set(ids.tolist()) != set(range(n))
                        or values.ndim != 2 or values.shape[0] != n or values.shape[1] < 2
                        or values.shape[1] != len(scene["seeds"][name])
                        or not np.isfinite(values).all() or np.any(values < -1e-7) or np.any(values > 1+1e-7)):
                    raise ValueError(f"Invalid or insufficient {name} bank")
            mu = np.empty(n)
            mu[ri] = reference.mean(axis=1)
            residual = _minimax_residual(scene["features"], mu)
            sigma = float(np.max(np.std(calibration, axis=1, ddof=1)))
            records.append({"scene_seed": seed, "minimax_residual": residual,
                            "max_episode_sample_sd": sigma,
                            "calibration_episodes_per_organization": calibration.shape[1],
                            "reference_episodes_per_organization": reference.shape[1]})
            signatures.add(_signature(scene))
            for partition in scene["seeds"].values():
                pilot_episode_seeds.update(partition)
            sources.append({"context": context, "scene_seed": seed, "access": access,
                            "scene_sha256": _hash_file(scene_path),
                            "raw_banks_sha256": _hash_file(bank_path),
                            "relative_directory": str(folder.relative_to(root))})
        if len(signatures) != 1:
            raise ValueError("Inconsistent features, catalogue or simulator configuration within context")
        per_context[context] = {"eta": 1.5*max(r["minimax_residual"] for r in records),
            "sigma": 2.0*max(r["max_episode_sample_sd"] for r in records),
            "scene_signature_sha256": next(iter(signatures)), "territory_count": len(records),
            "records": records}
    result = {"format": _CALIBRATION_FORMAT, "stage": "exploratory_secondary_not_certifying",
              "pilot_manifest_sha256": _hash_file(manifest_path), "pilot_config_sha256": manifest.get("config_sha256"),
              "pilot_source_sha256": manifest.get("source_sha256"), "pilot_territory_seeds": seeds,
              "pilot_episode_seeds": sorted(pilot_episode_seeds), "sources": sources, "contexts": per_context,
              "multipliers": {"eta": 1.5, "sigma": 2.0}, "delta": float(delta),
              "warnings": ["No deployment authorization or unconditional certificate is supplied.",
                  "H3 is assumed: finite-pilot minimax residuals do not bound every new territory or Monte Carlo reference error.",
                  "H4 is assumed: sample standard deviations, especially with only two episodes, do not establish a sub-Gaussian tail proxy.",
                  "Few independent pilot territories give fragile calibration; finite-reference Monte Carlo uncertainty is not propagated.",
                  "Freeze and record this artifact before seeing evaluation outcomes; the software cannot verify when this happened."]}
    result["calibration_sha256"] = _digest(result)
    return result


def calibrated_view(test_scene, calibration, *, delta=None):
    """Build a public fixed-bound scene without reading reference outcomes."""
    if calibration.get("format") != _CALIBRATION_FORMAT or calibration.get("stage") != "exploratory_secondary_not_certifying":
        raise ValueError("Expected an exploratory calibration artifact")
    if calibration.get("calibration_sha256") != _digest({k: v for k, v in calibration.items() if k != "calibration_sha256"}):
        raise ValueError("Calibration artifact SHA-256 mismatch")
    if delta is not None and (isinstance(delta, bool) or delta != calibration["delta"]):
        raise ValueError("delta must match the value frozen in the pilot calibration")
    delta = calibration["delta"]
    # Exclude reference data before validation or selection. The resulting
    # object has no access to the independent test reference means.
    view = copy.deepcopy({k: v for k, v in test_scene.items() if k != "reference_means"})
    view.get("metadata", {}).pop("reference_radii", None)
    validate_scene(view)
    if view["domain"] != "brasier" or view["context"] not in calibration["contexts"]:
        raise ValueError("Unsupported test domain or context")
    if view["scene_seed"] in calibration["pilot_territory_seeds"]:
        raise ValueError("Evaluation territory overlaps pilot territories")
    pilot_episode_seeds = set(calibration["pilot_episode_seeds"])
    if any(pilot_episode_seeds.intersection(partition) for partition in view["seeds"].values()):
        raise ValueError("Evaluation episode keys overlap pilot keys")
    params = calibration["contexts"][view["context"]]
    if _signature(view) != params["scene_signature_sha256"]:
        raise ValueError("Test scene and pilot have incompatible catalogue or simulator configuration")
    counts = view["metadata"].get("observation_counts")
    m = len(view["experiments"])
    if not isinstance(counts, list) or len(counts) != m or any(type(n) is not int or n < 1 for n in counts):
        raise ValueError("Fixed positive episode counts per observed organization are required")
    view["structural_bound"] = params["eta"]
    view["radii"] = [float(params["sigma"]*np.sqrt(2*np.log(2*m/delta)/n)) for n in counts]
    view["assumptions"]["H3"] = "assumed: finite-pilot minimax residual with factor 1.5; not a proved bound"
    view["assumptions"]["H4"] = "assumed: sub-Gaussian proxy from twice max pilot sample SD; not established"
    view["metadata"]["secondary_analysis"] = {"status": "exploratory_not_certifying", "calibration_sha256": calibration["calibration_sha256"],
        "pilot_manifest_sha256": calibration["pilot_manifest_sha256"], "delta": float(delta),
        "eta": params["eta"], "sigma": params["sigma"], "warnings": calibration["warnings"]}
    validate_scene(view)
    return view


def evaluate_calibrated(test_scene, calibration, *, delta=None):
    """Select using public data, then evaluate against untouched references."""
    view = calibrated_view(test_scene, calibration, delta=delta)
    chosen = select(*(view[k] for k in ("features", "experiments", "means", "radii", "costs", "structural_bound", "baseline", "targets")))
    # Only now are test reference means and their optional radii read.
    scoring = copy.deepcopy(view)
    scoring["reference_means"] = copy.deepcopy(test_scene.get("reference_means"))
    if "reference_radii" in test_scene.get("metadata", {}):
        scoring["metadata"]["reference_radii"] = copy.deepcopy(test_scene["metadata"]["reference_radii"])
    result = evaluate(scoring, chosen)
    result["analysis_role"] = "exploratory secondary; assumptions unestablished; not a certificate"
    result["calibration_sha256"] = calibration["calibration_sha256"]
    return {"selection": chosen, "evaluation": result}

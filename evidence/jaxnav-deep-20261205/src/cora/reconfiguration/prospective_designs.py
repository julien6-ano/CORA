"""Predeclared equal-budget C1 designs, without using reference values.

These transformations construct public analysis inputs only; no new simulator
calls occur. The JaxNav repetition is a logical replay of a deterministic
fixed-scene outcome, not evidence from independently recorded noisy episodes.
"""
from __future__ import annotations

from copy import deepcopy
import numpy as np

from .physical import hoeffding_radius
from .prospective import validate_scene

_PUBLIC = ("format", "domain", "context", "scene_seed", "states", "features", "baseline",
           "accessible", "targets", "costs", "experiments", "means", "radii", "structural_bound",
           "assumptions", "seeds")


def _public(scene):
    out = {k: deepcopy(scene[k]) for k in _PUBLIC}
    out["reference_means"] = None
    old = scene.get("metadata", {})
    out["metadata"] = {"access": old.get("access", "unspecified")}
    validate_scene(out)
    return out


def jaxnav_designs(scene4, scene8):
    """Return (addition, repetition): 8 x 1 versus 4 x 2 logical observations.

    This is valid for deterministic fixed-scene rollouts only. Both inputs must
    be independently constructed fixed prefixes of the same public scene.
    """
    four, eight = _public(scene4), _public(scene8)
    if four["domain"] != "jaxnav" or eight["domain"] != "jaxnav":
        raise ValueError("Two JaxNav scenes are required")
    if any("deterministic" not in design["assumptions"]["H4"].lower() for design in (four, eight)):
        raise ValueError("JaxNav repetition requires a declared deterministic fixed-scene rollout")
    if four["metadata"]["access"] != eight["metadata"]["access"]:
        raise ValueError("Designs must use the same experimental access")
    for key in ("context", "scene_seed", "states", "features", "baseline", "accessible", "targets", "costs", "structural_bound"):
        if four[key] != eight[key]:
            raise ValueError(f"Designs differ on {key}")
    if len(four["experiments"]) != 4 or len(eight["experiments"]) != 8 or four["experiments"] != eight["experiments"][:4]:
        raise ValueError("Expected nested fixed prefixes of 4 and 8")
    if not np.allclose(four["means"], eight["means"][:4], atol=1e-12, rtol=0) or any(four["radii"]) or any(eight["radii"]):
        raise ValueError("JaxNav repetition requires identical noiseless deterministic measurements")
    for design, counts in ((eight, [1]*8), (four, [2]*4)):
        design["metadata"].update(prefix=len(counts), budget=8, observation_counts=counts,
            design_role="predeclared logical deterministic replay; no stochastic episodes added")
    return eight, four


def brasier_designs(scene, raw):
    """Return (addition, repetition): 11 x 4 versus [8,8,7,7,7,7].

    Use only the fixed observation bank, the catalogue, and a predeclared
    simultaneous confidence level. Hoeffding's support assumption remains a
    simulator-specific scientific premise; it is not verified by this helper.
    """
    public = _public(scene)
    if public["domain"] != "brasier":
        raise ValueError("A BRASIER scene is required")
    indices = np.asarray(raw["observations_indices"])
    values = np.asarray(raw["observations_normalized_return"], dtype=float)
    if (indices.ndim != 1 or len(indices) != len(public["experiments"]) or
            indices.tolist() != public["experiments"] or len(indices) < 11 or
            values.ndim != 2 or values.shape[0] != len(indices) or values.shape[1] < 8 or
            not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1)):
        raise ValueError("Observation bank must align with >=11 probes and >=8 bounded samples each")
    delta = scene.get("metadata", {}).get("delta_observation")
    if not isinstance(delta, (int, float)) or isinstance(delta, bool) or not 0 < delta < 1:
        raise ValueError("A predeclared observation delta is required")
    designs = []
    for counts in ([4]*11, [8, 8, 7, 7, 7, 7]):
        result = deepcopy(public)
        n = len(counts)
        result["experiments"] = public["experiments"][:n]
        result["means"] = [float(values[i, :count].mean()) for i, count in enumerate(counts)]
        result["radii"] = [hoeffding_radius(0., 1., count, delta/n) for count in counts]
        result["metadata"].update(prefix=n, budget=sum(counts), observation_counts=counts,
            delta_observation=delta, design_role="predeclared fixed prefix of held observation bank",
            observation_bounds="Hoeffding union bound across this design's probes; conditional on declared [0,1] support")
        validate_scene(result)
        designs.append(result)
    return tuple(designs)

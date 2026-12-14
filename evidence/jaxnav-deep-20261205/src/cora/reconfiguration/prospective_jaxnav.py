"""Convert sealed, freshly recorded JaxNav scenes to the prospective protocol.

The native recorder stores the full deterministic catalogue for evaluation.
This adapter exposes only the pre-specified prefix as observations; the private
reference values must be removed before calling any selector.  It never fits an
interaction bound from the evaluation scene.
"""
from __future__ import annotations

from itertools import permutations
import json
from pathlib import Path

import numpy as np

from cora.reconfiguration.characterization_protocol import ordered_pool
from cora.reconfiguration.paths import Edge, shortest_plans
from cora.server.storage import digest

FORMAT = "cora-prospective-scene-v1"
NATIVE_FORMAT = "cora-conditioned-native-v1"


def _checked_scene(folder):
    folder = Path(folder)
    record = json.loads((folder / "COMPLETED.json").read_text())
    if record.get("format") != NATIVE_FORMAT:
        raise ValueError("Only sealed conditioned-native scenes are accepted")
    for relative, expected in record.get("files", {}).items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Unsafe trace path")
        source = folder / path
        if source.is_symlink() or not source.is_file() or digest(source) != expected:
            raise ValueError("Missing or modified sealed trace: " + relative)
    if "values.json" not in record.get("files", {}):
        raise ValueError("Values must be included in the scene seal")
    values = json.loads((folder / "values.json").read_text())
    for key in ("scene", "blocks", "seed", "role", "fingerprint"):
        if values.get(key) != record.get(key):
            raise ValueError("Scene values disagree with seal: " + key)
    return record, values


def swap_paths(states, swap_cost=.01):
    """Shortest admissible within-triad mission swaps; no physical execution."""
    states = [tuple(s) for s in states]
    local = tuple(permutations(range(3)))
    if not states or len(set(states)) != len(states) or (0, 0) not in states:
        raise ValueError("Expected unique two-triad states including the status quo")
    if not np.isfinite(swap_cost) or swap_cost < 0:
        raise ValueError("Nonnegative finite swap cost required")
    if any(len(s) != 2 or any(type(x) is not int or not 0 <= x < 6 for x in s) for s in states):
        raise ValueError("Invalid two-triad catalogue")
    edges = []
    for i, first in enumerate(states):
        for j, second in enumerate(states):
            changed = [b for b in range(2) if first[b] != second[b]]
            if len(changed) != 1:
                continue
            b = changed[0]
            # Two permutations differ by exactly one transposition iff exactly
            # two entries differ. Every endpoint is in the admissible catalogue.
            if sum(a != c for a, c in zip(local[first[b]], local[second[b]])) == 2:
                edges.append(Edge(i, j, float(swap_cost)))
    return shortest_plans(len(states), edges, states.index((0, 0)))


def scene_from_record(folder, *, access, prefix, structural_bound):
    """Build one preplanned access/prefix view from a sealed deterministic scene.

    ``structural_bound`` must be fixed from outside this evaluation scene. It is
    explicitly marked assumed, not established by empirical goodness of fit.
    """
    seal, row = _checked_scene(folder)
    if row.get("blocks") != 2 or row.get("scene") not in ("isolated", "shared"):
        raise ValueError("This adapter supports the six-agent two-triad design")
    if access not in ("full", "restricted"):
        raise ValueError("Access must be full or restricted")
    if not np.isfinite(structural_bound) or structural_bound < 0:
        raise ValueError("A finite pre-specified nonnegative structural bound is required")
    states = row["states"]
    reference = np.asarray(row["values"], dtype=float)
    if reference.shape != (len(states),) or not np.isfinite(reference).all():
        raise ValueError("One finite deterministic return per organization required")
    if states[0] != [0, 0]:
        raise ValueError("Expected status quo at row zero")
    paths = swap_paths(states)
    targets = paths["reachable"].tolist()
    excluded = set() if access == "full" else {(0, 1), (1, 0)}
    withheld = [s for i, s in enumerate(states) if tuple(s) in excluded or i not in targets]
    features, order = ordered_pool(states, withheld)
    if type(prefix) is not int or not 1 <= prefix <= len(order):
        raise ValueError("Probe prefix must fit the accessible reachable catalogue")
    pool = order[:prefix]
    costs = [float(v) if np.isfinite(v) else None for v in paths["costs"]]
    return {
        "format": FORMAT, "domain": "jaxnav", "context": row["scene"],
        "scene_seed": row["seed"], "states": states, "features": features.tolist(),
        "baseline": 0, "accessible": order, "targets": targets, "costs": costs,
        "experiments": pool, "means": reference[pool].tolist(), "radii": [0.] * len(pool),
        "structural_bound": float(structural_bound), "reference_means": reference.tolist(),
        "assumptions": {
            "H1": "assumed for pre-execution atomic installation; intermediate swaps not executed",
            "H2": "established for declared finite catalogue and graph, not physical transitions",
            "H3": "assumed pre-specified structural bound; not established by this adapter",
            "H4": "established zero rollout noise conditional on fixed deterministic scene and controller",
            "H5": "fixed rank-first probe prefix, independently of scene returns",
        },
        "seeds": {"development": [], "calibration": [], "observations": [], "reference": []},
        "metadata": {
            "stage": row["role"], "access": access, "prefix": prefix,
            "reference_kind": "deterministic exact fixed-scene rollout; common trajectory, no separate stochastic reference",
            "reference_radii": [0.] * len(states),
            "observation_noise": "none conditional on scene; repeated measurements add no precision",
            "structural_bound_source": "caller-supplied before evaluation; assumption, not a certificate",
            "transition_semantics": "state installed atomically before rollout; graph paths are plans only",
            "edge_operation": "single mission-assignment transposition within a triad, admissible endpoints",
            "edge_cost": .01, "plans": paths["plans"],
            "native_recorded_costs": row["costs"], "original_costs_are_graph_shortest": bool(
                np.allclose(np.asarray(row["costs"], float), paths["costs"])),
            "source_scene_seal_sha256": digest(Path(folder) / "COMPLETED.json"),
            "source_fingerprint": seal["fingerprint"],
            "selector_boundary": "Remove reference_means and metadata.native_recorded_costs before selection",
        },
    }

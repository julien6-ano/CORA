"""Public designs and controlled checks for ICAPS characterization study v1.

The estimators receive public features, costs, access and observed means only.
Reference vectors and residuals enter the evaluator after all intervals exist.
No simulator, training code or historical campaign is imported or modified.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from typing import Any

import numpy as np

from cora.constrained.features import BlockFeatures
from cora.reconfiguration.box_reconstruction import affine_box_intervals
from cora.reconfiguration.identified_set import identified_intervals

METHODS = ("best_observed", "affine_optimal_box", "conditioned_set")


@dataclass(frozen=True)
class PublicDesign:
    states: tuple[tuple[int, int], ...]
    features: np.ndarray
    pool: np.ndarray
    costs: np.ndarray
    baseline: int
    target: int
    metadata: dict[str, Any]


def _distance(edges, start, end):
    frontier = [(start, 0)]
    visited = {start}
    adjacency = {}
    for left, right in edges:
        a, b = (0, left), (1, right)
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)
    for node, distance in frontier:
        if node == end:
            return distance
        for neighbor in adjacency.get(node, []):
            if neighbor not in visited:
                visited.add(neighbor)
                frontier.append((neighbor, distance + 1))
    return None


def make_support(name: str, local_states: int = 6) -> PublicDesign:
    """Deterministic, outcome-independent pools with baseline 00 and target 11.

    Path pools are spanning trees: eleven observations and rank eleven.  The
    disconnected control has eleven observations and rank ten.  The cycle
    control adds one edge to path_5, shortens its target path to three and
    therefore has twelve observations; this difference is explicitly recorded.
    """
    if local_states != 6:
        raise ValueError("The frozen large-catalogue protocol uses six local states")
    states = tuple(product(range(local_states), repeat=2))
    path_name = "path_5" if name == "cycle" else name
    if path_name in {"path_3", "path_5", "path_7"}:
        distance = int(path_name[-1])
        middle = (distance - 1) // 2
        # L1-R2-L2-...-R_(middle+1)-L_(middle+1)-R1.
        edges = [(1, 2)]
        for k in range(2, middle + 2):
            edges.append((k, k))
            edges.append((k, 1 if k == middle + 1 else k + 1))
        edges += [(0, 0), (0, 2)]
        used_left = {i for i, _ in edges}
        used_right = {j for _, j in edges}
        edges += [(i, 0) for i in range(local_states) if i not in used_left]
        edges += [(0, j) for j in range(local_states) if j not in used_right]
        if name == "cycle":
            edges.append((2, 1))
    elif name == "disconnected":
        edges = [(0, 0), (1, 0), (2, 0), (0, 2), (0, 3), (1, 2),
                 (3, 1), (4, 1), (5, 1), (3, 4), (3, 5)]
    else:
        raise ValueError("Unknown public support: " + name)
    pool = np.array(sorted(states.index(edge) for edge in edges), dtype=int)
    features = BlockFeatures((local_states, local_states)).matrix(states)
    costs = .01 * np.array([sum(s != 0 for s in state) for state in states])
    baseline, target = states.index((0, 0)), states.index((1, 1))
    assert baseline in pool and target not in pool and len(set(pool)) == len(pool)
    return PublicDesign(states, features, pool, costs, baseline, target, {
        "name": name, "catalogue_size": len(states), "pool_size": len(pool),
        "feature_dimension": features.shape[1],
        "experimental_rank": int(np.linalg.matrix_rank(features[pool])),
        "target_shortest_path": _distance(edges, (0, 1), (1, 1)),
        "admissibility": "all 36 two-block controlled organizations are valid",
        "experimental_access": "declared graph edges only; imposed access restriction",
        "cost_rule": "known .01 deployment cost per changed block; no experimental cost advantage",
        "pool_construction_uses_outcomes": False,
        "secondary": name == "cycle",
    })


def contrast_diagnostics(features, experiments, baseline=0, tolerance=1e-9):
    """Numerical row-space tests and coefficient-direction ambiguity witnesses."""
    x = np.asarray(features, float)
    e = np.asarray(experiments, int)
    design = x[e]
    result = []
    for target in range(len(x)):
        contrast = x[target] - x[baseline]
        weights = np.linalg.lstsq(design.T, contrast, rcond=1e-12)[0]
        remainder = contrast - design.T @ weights
        identifiable = np.linalg.norm(remainder) <= tolerance
        row = {"target": target, "identifiable": bool(identifiable),
               "equality_residual": float(np.linalg.norm(remainder))}
        if not identifiable:
            witness = remainder / np.linalg.norm(remainder)
            row["ambiguity_witness"] = {
                "theta_direction": witness.tolist(),
                "observed_max_difference": float(np.abs(design @ witness).max(initial=0.)),
                "contrast_difference": float(contrast @ witness),
                "formal_arithmetic_verified": False}
        result.append(row)
    return result


def best_observed(features, pool, means, radii, costs, baseline=0):
    """Direct measured-value comparator using the same public observation box."""
    n = len(features)
    e = np.asarray(pool, int)
    y, rho, c = np.asarray(means), np.asarray(radii), np.asarray(costs)
    position = int(np.flatnonzero(e == baseline)[0])
    rows = [{"target": t, "lower": None, "upper": None,
             "identifiable": False} for t in range(n)]
    for j, target in enumerate(e):
        center = float(y[j] - y[position] - c[target])
        radius = float(rho[j] + rho[position])
        rows[int(target)] = {"target": int(target), "lower": center - radius,
                             "upper": center + radius, "identifiable": True}
    rows[baseline] = {"target": baseline, "lower": 0., "upper": 0.,
                      "identifiable": True}
    eligible = [row for row in rows if row["lower"] is not None]
    best = max(row["lower"] for row in eligible)
    suggestion = baseline if best <= 1e-8 else min(
        row["target"] for row in eligible if row["lower"] >= best - 1e-8)
    return {"status": "partial", "suggested_index": suggestion, "intervals": rows,
            "adoption_authorized": False}


def evaluate_public(features, pool, means, radii, costs, eta, *, established):
    """Estimator boundary: no truth, coefficients or unobserved values allowed."""
    y, rho = np.asarray(means), np.asarray(radii)
    return {
        "best_observed": best_observed(features, pool, y, rho, costs),
        "affine_optimal_box": affine_box_intervals(
            features, pool, y, rho, costs, eta, strategy="optimal"),
        "conditioned_set": identified_intervals(
            features, pool, y-rho, y+rho, costs, structural_bound=eta,
            assumptions_established=established),
    }


def assess(result, truth, costs, pool, *, established):
    """Private post-decision evaluation; every target remains in denominators."""
    truth, costs = np.asarray(truth), np.asarray(costs)
    gains = truth - truth[0] - costs
    rows = result.get("intervals", [])
    finite = [row for row in rows if row.get("lower") is not None
              and row.get("upper") is not None]
    covered = [row["lower"]-1e-6 <= gains[row["target"]] <= row["upper"]+1e-6
               for row in finite]
    widths = [row["upper"] - row["lower"] for row in finite
              if row["target"] not in pool]
    proposed = int(result.get("suggested_index", 0))
    # A model assumption is not a numerical certificate. Keep the scientific
    # proposal metrics separate from any explicitly authorized decision.
    authorized = int(result.get("selected_index", 0)) if (
        established and result.get("adoption_authorized") is True) else 0
    return {"status": result["status"], "suggested_index": proposed,
            "authorised_index": authorized,
            "proposal_regret": float(gains.max() - gains[proposed]),
            "proposal_harmful": bool(gains[proposed] < -1e-6),
            "proposal_untested": bool(proposed not in pool),
            "proposal_abstained": proposed == 0,
            "target_count": len(truth), "finite_target_count": len(finite),
            "unsupported_target_count": len(truth) - len(finite),
            "covered_target_count": int(sum(covered)),
            "coverage_all_targets": float(sum(covered) / len(truth)),
            "finite_intervals_covered": bool(all(covered)) if finite else None,
            "mean_untested_width": float(np.mean(widths)) if widths else None,
            "assumptions_established": bool(established), "intervals": rows}


def tree_sharpness_witness(design: PublicDesign, eta=.2):
    """Two indistinguishable bounded-residual worlds attaining tree amplification.

    The constructor is evaluator-only: it must not be used to tune an estimator.
    It requires independent experimental rows, as holds for the declared trees.
    """
    x, e, t = design.features, design.pool, design.target
    if np.linalg.matrix_rank(x[e]) != len(e):
        raise ValueError("Independent experimental rows required")
    fit = affine_box_intervals(x, e, np.zeros(len(e)), np.zeros(len(e)),
                               np.zeros(len(x)), eta, targets=[0, t])
    row = fit["intervals"][-1]
    if not row["identifiable"]:
        raise ValueError("The target contrast is not identifiable")
    b = np.zeros(len(x)); b[t] = 1.; b[0] = -1.
    mismatch = -b.copy(); mismatch[e] += np.asarray(row["weights"])
    residual = eta * np.sign(mismatch)
    theta = np.linalg.lstsq(x[e], -residual[e], rcond=1e-12)[0]
    world = x @ theta + residual
    if world[t] - world[0] < 0:
        world, residual, theta = -world, -residual, -theta
    return {"negative_world": (-world).tolist(), "positive_world": world.tolist(),
            "residual_positive": residual.tolist(), "theta_positive": theta.tolist(),
            "observed_max_difference": float(np.abs(2*world[e]).max()),
            "contrast_half_separation": float(abs(world[t] - world[0])),
            "amplification": row["bias_amplification"],
            "uniform_error_bound": float(eta * row["bias_amplification"])}


def three_block_counterexample():
    """Connected three-part hypergraph with a nonidentifiable contrast."""
    states = tuple(product(range(2), repeat=3))
    x = BlockFeatures((2, 2, 2)).matrix(states)
    # Edges 000, 011, 101 connect all six local vertices, but rank is only 3.
    pool = np.array([states.index(s) for s in ((0, 0, 0), (0, 1, 1), (1, 0, 1))])
    diagnostics = contrast_diagnostics(x, pool)
    target = states.index((1, 1, 0))
    return {"states": states, "features": x.tolist(), "pool": pool.tolist(),
            "hypergraph_connected": True, "rank": int(np.linalg.matrix_rank(x[pool])),
            "feature_dimension": x.shape[1], "target": target,
            "target_diagnostic": diagnostics[target]}


def exact_small_augmentation(max_configurations=512):
    """Enumerate all candidate subsets on 3x3; report incomplete search honestly.

    Initial access is disconnected.  Target 11 is unobserved.  Ranking and
    amplification are evaluated without outcomes; repetition cannot change
    either.  Costs are one per new experiment.  This is an exact enumeration of
    finite subsets, using numerical LPs for amplification, not a new solver.
    """
    states = tuple(product(range(3), repeat=2))
    x = BlockFeatures((3, 3)).matrix(states)
    initial = [states.index(s) for s in ((0, 0), (1, 0), (2, 1), (2, 2))]
    target = states.index((1, 1))
    forbidden = {states.index((0, 1)), target}
    candidates = [i for i in range(9) if i not in initial and i not in forbidden]
    rows = []
    total = 2**len(candidates)
    for count in range(len(candidates)+1):
        for subset in combinations(candidates, count):
            if len(rows) >= max_configurations:
                return {"status": "unresolved", "configurations_explored": len(rows),
                        "configurations_required": total, "rows": rows,
                        "reason": "Predeclared configuration limit reached; no optimality claim"}
            pool = np.array(sorted(initial + list(subset)), int)
            fit = affine_box_intervals(x, pool, np.zeros(len(pool)), np.zeros(len(pool)),
                                       np.zeros(9), 1., targets=[0, target])
            row = fit["intervals"][-1]
            rows.append({"added": list(subset), "new_experimental_cost": count,
                         "rank": int(np.linalg.matrix_rank(x[pool])),
                         "identifiable": row["identifiable"],
                         "amplification": row["bias_amplification"]})
    optima = []
    for count in range(len(candidates)+1):
        feasible = [row for row in rows if len(row["added"]) <= count and row["identifiable"]]
        optima.append({"added_budget": count,
                       "minimum_amplification": min(r["amplification"] for r in feasible) if feasible else None,
                       "maximum_rank": max(r["rank"] for r in rows if len(r["added"]) <= count)})
    # Public greedy comparators, tie-breaking by catalogue index.
    rank_pool = list(initial)
    rank_path = []
    for _ in candidates:
        remaining = [i for i in candidates if i not in rank_pool]
        chosen = max(remaining, key=lambda i: (np.linalg.matrix_rank(x[rank_pool+[i]]), -i))
        rank_pool.append(chosen)
        ref = next(row for row in rows if set(row["added"]) == set(rank_pool)-set(initial))
        rank_path.append({"added_index": chosen, **ref})
    amplification_pool = list(initial)
    amplification_path = []
    for _ in candidates:
        remaining = [i for i in candidates if i not in amplification_pool]
        options = [(i, next(row for row in rows if set(row["added"]) ==
                           (set(amplification_pool)-set(initial)) | {i})) for i in remaining]
        chosen, ref = min(options, key=lambda pair: (
            np.inf if pair[1]["amplification"] is None else pair[1]["amplification"],
            -pair[1]["rank"], pair[0]))
        amplification_pool.append(chosen)
        amplification_path.append({"added_index": chosen, **ref})
    return {"status": "complete", "states": states, "initial_pool": initial,
            "candidates": candidates, "forbidden_experiments": sorted(forbidden),
            "target": target, "rows": rows,
            "configurations_explored": len(rows), "configurations_required": total,
            "optima_by_added_budget": optima, "rank_greedy_path": rank_path,
            "amplification_greedy_path": amplification_path,
            "repetition": {"changes_rank": False, "changes_amplification": False},
            "scope": "All subsets examined; numerical LPs, unit experimental costs, no observation access"}

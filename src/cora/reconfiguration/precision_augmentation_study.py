"""Outcome-independent experiment additions for one declared precision target.

This controlled study separates identification from precision.  The greedy
rules are classical numerical design heuristics, not new guarantees.  No public
planning function accepts a value table, residual vector or observed outcome.
"""
from __future__ import annotations

from itertools import combinations, product

import numpy as np

from cora.constrained.features import BlockFeatures
from cora.reconfiguration.box_reconstruction import affine_box_intervals
from cora.reconfiguration.characterization_study import make_support
from cora.reconfiguration.identified_set import finite_horizon_subgaussian_radius


METHODS = ("repeat", "rank_greedy", "precision_greedy")
TOLERANCE = 1e-8


def balanced_counts(pool, budget):
    """Spend exactly B queries, with deterministic catalogue-order remainders."""
    e = np.asarray(pool)
    if (e.ndim != 1 or not len(e) or not np.issubdtype(e.dtype, np.integer)
            or len(set(e.tolist())) != len(e) or np.any(e < 0)
            or not np.array_equal(e, np.sort(e))):
        raise ValueError("Unique sorted nonnegative experimental indices required")
    if type(budget) is not int or budget < len(e):
        raise ValueError("Budget must give every selected organization a measurement")
    counts = np.full(len(e), budget // len(e), dtype=int)
    counts[:budget % len(e)] += 1
    return counts


def _fit(features, pool, costs, baseline, target, budget, sigma, eta, delta,
         max_pulls, *, all_targets=False):
    e = np.asarray(sorted(pool), dtype=int)
    counts = balanced_counts(e, budget)
    rho = finite_horizon_subgaussian_radius(
        counts, sigma, len(features), max_pulls, delta)
    result = affine_box_intervals(features, e, np.zeros(len(e)), rho, costs,
                                 eta, baseline=baseline,
                                 targets=None if all_targets else [baseline, target])
    focal = next(row for row in result["intervals"] if row["target"] == target)
    return e, counts, rho, result, focal


def _radius_key(row):
    # Treat numerical equality as a tie, then use public rank/catalogue order.
    return np.inf if row["radius"] is None else round(float(row["radius"]), 10)


def choose_additions(features, initial_pool, candidates, costs, baseline, target,
                     method, additions, budget, sigma, eta, delta, max_pulls):
    """Return a pre-outcome path; candidates exclude the untestable target.

    Greedy precision scores the *complete balanced allocation* after each
    tentative addition.  It need not minimize radius for a final k-set.  Rank
    ties use catalogue index, so full-rank trees make it a transparent order
    control.  Repeat adds nothing, whatever nominal k was requested.
    """
    x = np.asarray(features, float)
    initial = tuple(sorted(int(i) for i in initial_pool))
    available = tuple(sorted(int(i) for i in candidates))
    if (len(set(initial)) != len(initial) or len(set(available)) != len(available)
            or set(initial) & set(available) or target in initial or target in available
            or baseline not in initial or min(initial + available, default=0) < 0
            or max(initial + available, default=0) >= len(x)):
        raise ValueError("Disjoint admissible initial/candidate pools and an untestable target required")
    if method not in METHODS or type(additions) is not int or not 0 <= additions <= len(available):
        raise ValueError("Known method and feasible nonnegative addition count required")
    balanced_counts(np.array(initial), budget)
    if budget < len(initial) + additions and method != "repeat":
        raise ValueError("Budget cannot measure every requested addition")
    if method == "repeat":
        return {"added": [], "steps": [], "requested_additions": additions,
                "actual_additions": 0, "outcome_access": False}
    chosen, steps = [], []
    for step in range(additions):
        scores = []
        for candidate in available:
            if candidate in chosen:
                continue
            pool = sorted(initial + tuple(chosen) + (candidate,))
            rank = int(np.linalg.matrix_rank(x[pool]))
            if method == "precision_greedy":
                _, _, _, _, row = _fit(x, pool, costs, baseline, target,
                    budget, sigma, eta, delta, max_pulls)
                key = (_radius_key(row), -rank, candidate)
                radius = row["radius"]
            else:
                key, radius = (-rank, candidate), None
            scores.append((key, candidate, rank, radius))
        _, candidate, rank, radius = min(scores, key=lambda entry: entry[0])
        chosen.append(candidate)
        steps.append({"step": step + 1, "candidate": candidate,
                      "rank_after_addition": rank,
                      "public_radius_used_for_selection": radius})
    return {"added": chosen, "steps": steps, "requested_additions": additions,
            "actual_additions": len(chosen), "outcome_access": False}


def make_plan(support, method, additions, budget, sigma, eta=.2, delta=.05,
              max_pulls=1024):
    """Freeze features, access, allocation and all affine weights before Y."""
    design = make_support(support)
    candidates = [i for i in range(len(design.states))
                  if i not in design.pool and i != design.target]
    selected = choose_additions(design.features, design.pool, candidates,
        design.costs, design.baseline, design.target, method, additions,
        budget, sigma, eta, delta, max_pulls)
    pool = sorted(design.pool.tolist() + selected["added"])
    e, counts, rho, fitted, focal = _fit(design.features, pool, design.costs,
        design.baseline, design.target, budget, sigma, eta, delta, max_pulls,
        all_targets=True)
    return {"schema_version": 1, "support": support, "method": method,
        "budget": budget, "noise_proxy_std": sigma, "eta": eta,
        "delta": delta, "max_pulls": max_pulls,
        "baseline": design.baseline, "target": design.target,
        "target_untestable": True, "initial_pool": design.pool.tolist(),
        "experimental_candidates": candidates, "experiment_order": e.tolist(),
        "counts": counts.tolist(), "observation_radii": rho.tolist(),
        "deployment_costs": design.costs.tolist(),
        "experimental_query_cost": 1.,
        "logical_queries": int(counts.sum()),
        "new_organizations": len(selected["added"]),
        "rank_initial": design.metadata["experimental_rank"],
        "rank_final": int(np.linalg.matrix_rank(design.features[e])),
        "target_identifiable": focal["identifiable"],
        "target_radius": focal["radius"],
        "target_statistical_radius": focal["statistical_radius"],
        "target_amplification": focal["bias_amplification"],
        "interval_templates": fitted["intervals"],
        "solver_status": fitted["status"],
        "solver_diagnostics": fitted["solver_diagnostics"],
        "formal_arithmetic_verified": False,
        "public_inputs_only": True, "outcomes_used_for_plan": False,
        "precision_definition": "uniform affine contrast half-width, before outcomes; known deployment cost does not change radius",
        **selected}


def public_plans(cfg):
    """Compute once, sharing repeated nominal-k controls by explicit references."""
    plans, references, cache = {}, {}, {}
    for support, sigma, budget, method, added in product(
            cfg["supports"], cfg["noise_proxy_std"], cfg["budgets"],
            cfg["methods"], cfg["addition_counts"]):
        key = plan_key(support, sigma, budget, method, added)
        canonical = plan_key(support, sigma, budget, method,
                             0 if method == "repeat" else added)
        if canonical not in cache:
            cache[canonical] = make_plan(support, method,
                0 if method == "repeat" else added, budget, sigma,
                cfg["declared_eta"], cfg["delta"], max(cfg["budgets"]))
            plans[canonical] = cache[canonical]
        references[key] = canonical
    return {"schema_version": 1, "plans": plans, "references": references,
            "outcome_access": False,
            "cache_scope": "Public designs/allocations/weights only; no measurement or private oracle"}


def plan_key(support, sigma, budget, method, additions):
    return f"{support}/sigma_{float(sigma):g}/budget_{budget}/{method}/k_{additions}"


def apply_plan(plan, means, *, assumptions_established):
    """Apply fixed public weights for a controlled simulation, not deployment.

    Established model/noise assumptions do not establish exact arithmetic. The
    numerical proposal remains available for study metrics; neither a supplied
    flag nor a field in a plan authorizes a real reorganization.
    """
    if not isinstance(assumptions_established, (bool, np.bool_)):
        raise ValueError("assumptions_established must be an explicit boolean")
    y = np.asarray(means, float)
    if y.shape != (len(plan["experiment_order"]),) or not np.isfinite(y).all():
        raise ValueError("A finite mean for each selected experiment is required")
    rows = []
    for template in plan["interval_templates"]:
        row = dict(template)
        if row["weights"] is not None:
            center = float(np.dot(row["weights"], y)
                           - plan["deployment_costs"][row["target"]])
            row.update(center=center, lower=center-row["radius"], upper=center+row["radius"])
        rows.append(row)
    finite = [row for row in rows if row["identifiable"]]
    best = max(row["lower"] for row in finite)
    candidate = (plan["baseline"] if best <= TOLERANCE else min(
        row["target"] for row in finite if row["lower"] >= best-TOLERANCE))
    focal = next(row for row in rows if row["target"] == plan["target"])
    return {"intervals": rows, "proposed_index": candidate,
        "conditional_simulation_index": candidate if assumptions_established else plan["baseline"],
        "authorized_index": plan["baseline"],
        "assumptions_established": bool(assumptions_established),
        "target_lower": focal["lower"], "target_upper": focal["upper"],
        "target_positive_lower": focal["lower"] is not None and focal["lower"] > TOLERANCE,
        "adoption_authorized": False, "formal_arithmetic_verified": False,
        "authorization_scope": "numerical simulation only; no real deployment authorization",
        "outcome_access": "selected means only; no reference table or unobserved outcome"}


def evaluate_private(plan, result, reference_values, precisions):
    """Post-decision metrics; reference values never return to planning.

    Legacy results can be evaluated without interpreting their former
    ``authorized_index`` field as permission for real deployment.
    """
    truth = np.asarray(reference_values, float)
    costs = np.asarray(plan["deployment_costs"], float)
    if truth.shape != costs.shape or not np.isfinite(truth).all():
        raise ValueError("Finite evaluation-only catalogue reference required")
    gains = truth-truth[plan["baseline"]]-costs
    focal = next(row for row in result["intervals"] if row["target"] == plan["target"])
    finite = [row for row in result["intervals"] if row["identifiable"]]
    covered = [row["lower"]-TOLERANCE <= gains[row["target"]]
               <= row["upper"]+TOLERANCE for row in finite]
    chosen = result["proposed_index"]
    radius = focal["radius"]
    return {"target_identifiable": focal["identifiable"],
        "target_radius": radius,
        "precision_attained": {str(float(epsilon)): bool(
            radius is not None and radius <= epsilon+TOLERANCE)
            for epsilon in precisions},
        "target_interval_covered": (bool(focal["lower"]-TOLERANCE
            <= gains[plan["target"]] <= focal["upper"]+TOLERANCE)
            if focal["identifiable"] else None),
        "target_positive_lower": result["target_positive_lower"],
        "target_gain_reference_only": float(gains[plan["target"]]),
        "finite_target_count": len(finite),
        "unsupported_target_count": len(truth)-len(finite),
        "covered_target_count": int(sum(covered)),
        "coverage_all_targets": float(sum(covered)/len(truth)),
        "finite_intervals_simultaneously_covered": bool(all(covered)),
        "proposal_regret": float(gains.max()-gains[chosen]),
        "proposal_harmful": bool(gains[chosen] < -TOLERANCE),
        "proposal_abstained": chosen == plan["baseline"],
        "proposal_untested": chosen not in plan["experiment_order"],
        "target_selected": chosen == plan["target"],
        "proposed_index": chosen, "authorized_index": plan["baseline"],
        "conditional_simulation_index": result.get("conditional_simulation_index",
            chosen if result.get("assumptions_established") is True else plan["baseline"]),
        "adoption_authorized": False, "formal_arithmetic_verified": False,
        "logical_queries": plan["logical_queries"],
        "new_organizations": plan["new_organizations"],
        "rank_final": plan["rank_final"],
        "target_amplification": plan["target_amplification"],
        "target_statistical_radius": plan["target_statistical_radius"]}


def exact_precision_reference(*, budget, sigma, eta=.2, delta=.05,
                              max_pulls=1024, max_configurations=8):
    """All eight subsets on one 3x3 fixture, or honestly unresolved.

    Numerical LPs supply radii. Exhaustive subset search establishes the finite
    combinatorial optimum only when the predeclared cap permits every subset.
    """
    states = tuple(product(range(3), repeat=2))
    x = BlockFeatures((3, 3)).matrix(states)
    initial = [states.index(s) for s in ((0, 0), (1, 0), (2, 1), (2, 2))]
    target = states.index((1, 1))
    forbidden = {states.index((0, 1)), target}
    candidates = [i for i in range(9) if i not in initial and i not in forbidden]
    if type(max_configurations) is not int or max_configurations < 0:
        raise ValueError("Nonnegative search cap required")
    rows = []
    for count in range(len(candidates)+1):
        for subset in combinations(candidates, count):
            if len(rows) >= max_configurations:
                return {"status": "unresolved", "rows": rows,
                    "configurations_explored": len(rows),
                    "configurations_required": 2**len(candidates),
                    "reason": "Configuration cap reached; no optimality certificate"}
            pool, counts, rho, _, focal = _fit(x, sorted(initial+list(subset)),
                np.zeros(9), 0, target, budget, sigma, eta, delta, max_pulls)
            rows.append({"added": list(subset), "new_organizations": count,
                "pool": pool.tolist(), "counts": counts.tolist(),
                "observation_radii": rho.tolist(),
                "identifiable": focal["identifiable"], "radius": focal["radius"],
                "amplification": focal["bias_amplification"],
                "rank": int(np.linalg.matrix_rank(x[pool]))})
    optima = []
    for k in range(len(candidates)+1):
        options = [r for r in rows if r["new_organizations"] <= k and r["identifiable"]]
        best = min(options, key=lambda r: (_radius_key(r), r["new_organizations"], r["added"])) if options else None
        optima.append({"maximum_additions": k, "minimum_radius": best["radius"] if best else None,
                       "optimal_added": best["added"] if best else None})
    return {"status": "complete", "states": states, "initial_pool": initial,
        "candidates": candidates, "forbidden_experiments": sorted(forbidden),
        "target": target, "rows": rows, "optima_by_added_budget": optima,
        "configurations_explored": len(rows), "configurations_required": 2**len(candidates),
        "scope": "All subsets on this 3x3 fixture only; balanced fixed query budget; numerical LP tolerance, not exact arithmetic"}

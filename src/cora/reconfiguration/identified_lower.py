"""Decision-only projection of CORA's compatible value set.

This separate, opt-in API computes lower bounds only. It never authorizes
deployment and does not produce upper bounds or a regret certificate.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from .identified_set import _solver_diagnostics, _validated_inputs


def identified_lower_decision(
    features,
    experiments,
    observation_lower,
    observation_upper,
    costs,
    baseline: int = 0,
    targets=None,
    structural_bound: float = 0.0,
    *,
    assumptions_established: bool = False,
    return_bounds=None,
    tolerance: float = 1e-8,
    analytic_observed: bool = False,
) -> dict[str, Any]:
    """Return a diagnostic lower-bound maximizer without upper-bound LPs.

    The compatible set and input contract are the same as for
    ``identified_intervals``. In exact arithmetic, finite lower and upper
    objectives coincide as a boundedness *property*: with no public return
    bounds the recession cone is a linear subspace, and with the currently
    accepted finite two-sided bounds all contrasts are bounded. This does not
    extend to one-sided supports, which the input validator rejects.

    On a nonempty compatible set containing the true means and with valid
    costs, the exact lower-bound maximizer has nonnegative expected net gain
    because the status quo is eligible. No upper intervals, upper regret
    bound, or comparison against another target's upper bound is computed.

    Floating-point feasibility, objective boundedness and rank can be wrong.
    This API does not run upper-objective LPs, so it cannot detect failures
    specific to them. Its status or suggestion can differ numerically from
    the full-interval implementation, especially near tolerance boundaries.
    The selected deployment remains the baseline even when assumptions are
    asserted; none of these numerical diagnostics is an operational guarantee.
    """
    if not isinstance(assumptions_established, (bool, np.bool_)):
        raise ValueError("assumptions_established must be an explicit boolean")
    if not isinstance(analytic_observed, (bool, np.bool_)):
        raise ValueError("analytic_observed must be an explicit boolean")
    x, e, low, high, c, t, f_bounds = _validated_inputs(
        features, experiments, observation_lower, observation_upper, costs,
        baseline, targets, structural_bound, return_bounds, tolerance)
    n, d = x.shape
    model = sparse.hstack((-sparse.csr_matrix(x), sparse.eye(n)), format="csr")
    observed = sparse.hstack((sparse.csr_matrix((len(e), d)), sparse.eye(n, format="csr")[e]), format="csr")
    matrix = sparse.vstack((model, -model, observed, -observed), format="csr")
    rhs = np.r_[np.full(2 * n, structural_bound), high, -low]
    bounds = np.vstack((np.tile([-np.inf, np.inf], (d, 1)), f_bounds))
    scipy_bounds = [(None if not np.isfinite(lo) else lo, None if not np.isfinite(hi) else hi)
                    for lo, hi in bounds]
    solver_tol = max(1e-10, min(1e-7, tolerance))

    def solve(objective):
        options = {"primal_feasibility_tolerance": solver_tol,
                   "dual_feasibility_tolerance": solver_tol}
        result = linprog(objective, A_ub=matrix, b_ub=rhs, bounds=scipy_bounds,
                         method="highs", options=options)
        initial_status = None
        if result.status in (2, 4) and np.any(objective):
            initial_status = int(result.status)
            result = linprog(objective, A_ub=matrix, b_ub=rhs, bounds=scipy_bounds,
                             method="highs", options={**options, "presolve": False})
        diagnostics, valid = _solver_diagnostics(result, matrix, rhs, bounds, objective, tolerance)
        if initial_status is not None:
            diagnostics["status_before_retry_without_presolve"] = initial_status
        return result, diagnostics, valid

    common = {
        "mode": "lower_only", "baseline": int(baseline), "selected_index": int(baseline),
        "suggested_index": int(baseline), "adopted": False, "adoption_authorized": False,
        "conditional_certificate": False, "assumptions_established": bool(assumptions_established),
        "formal_arithmetic_verified": False, "lower_bounds_certified": False,
        "status_certified": False, "upper_bounds_computed": False,
        "regret_upper_bound": None, "diagnostic_regret_estimate": None,
        "target_count": len(t), "observation_count": len(e),
        "structural_bound": float(structural_bound), "numerical_tolerance": float(tolerance),
        "unsupported_targets": [], "lower_bounds": [],
        "scope": "lower objectives only; floating-point diagnostic, not an operational certificate",
        "limitations": ["upper objectives and their possible numerical failures are not checked",
                        "ordering of lower and upper numerical endpoints is not checked",
                        "no upper intervals, comparison to upper bounds or regret bound is available",
                        "model, observation boxes, graph and costs require separate justification"],
    }
    feasibility, diagnostics, checked = solve(np.zeros(d + n))
    common["feasibility_diagnostics"] = diagnostics
    if feasibility.status == 2:
        return {**common, "status": "inconsistent_model",
                "reason": "Floating-point infeasibility is not an exact-arithmetic proof"}
    if not feasibility.success or not checked:
        return {**common, "status": "numerical_failure",
                "reason": "Feasibility was not established numerically"}

    positions = {int(index): i for i, index in enumerate(e)} if analytic_observed else {}
    base_pos = positions.get(int(baseline))
    point_base = base_pos is not None and low[base_pos] == high[base_pos]
    shortcut_count, rows, any_failure = 0, [], False
    for target in t:
        if target == baseline:
            rows.append({"target": int(target), "status": "finite", "lower": 0.0})
            continue
        target_pos = positions.get(int(target))
        if point_base and target_pos is not None and low[target_pos] == high[target_pos]:
            value = float(low[target_pos]) - float(low[base_pos]) - float(c[target])
            if np.isfinite(value):
                rows.append({"target": int(target), "status": "finite", "lower": value,
                             "lower_diagnostics": {"method": "direct_point_observations",
                                                   "formal_arithmetic_verified": False,
                                                   "numerical_checks_passed": True}})
                shortcut_count += 1
                continue
        objective = np.zeros(d + n)
        objective[d + target], objective[d + baseline] = 1.0, -1.0
        fit, info, valid = solve(objective)
        row = {"target": int(target), "lower_diagnostics": info}
        if fit.status == 3:
            row.update(status="unbounded_below", lower=None)
            common["unsupported_targets"].append(int(target))
        elif not valid:
            row.update(status="numerical_failure", lower=None)
            any_failure = True
        else:
            value = float(fit.fun - c[target])
            if not np.isfinite(value):
                row.update(status="numerical_failure", lower=None)
                any_failure = True
            else:
                row.update(status="finite", lower=value)
        rows.append(row)
    common["lower_bounds"] = rows
    if analytic_observed:
        common["observed_point_shortcuts"] = shortcut_count
    common["finite_lower_count"] = sum(row["status"] == "finite" for row in rows)
    if any_failure:
        return {**common, "status": "numerical_failure",
                "reason": "At least one lower-objective LP failed numerical checks"}

    supported = [row for row in rows if row["status"] == "finite"]
    best = max(row["lower"] for row in supported)
    suggestion = int(baseline) if best <= tolerance else min(
        row["target"] for row in supported if row["lower"] >= best - tolerance)
    common["suggested_index"] = suggestion
    return {**common, "status": "unsupported" if common["unsupported_targets"] else "feasible"}

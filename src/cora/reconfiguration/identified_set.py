"""Conditional value intervals from public observations and a declared model.

This is classical set-membership estimation and LP duality, specialized to
CORA's finite catalogue.  It is not a causal graph recovery algorithm.  The
public input contains no reference return vector.  LPs use floating arithmetic;
their diagnostics do not constitute an exact-arithmetic certificate.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def bounded_return_proxy(return_lower: float, return_upper: float) -> float:
    """Hoeffding sub-Gaussian standard-deviation proxy for a known support.

    This is a support bound, not an estimated variance.  The caller must justify
    the bounds from the observation generator or simulator before certification.
    """
    if not np.isfinite([return_lower, return_upper]).all() or return_lower > return_upper:
        raise ValueError("Finite ordered bounds on every return are required")
    return float((return_upper - return_lower) / 2.0)


def finite_horizon_subgaussian_radius(
    counts: Any,
    noise_proxy_std: float,
    catalogue_size: int,
    max_pulls: int,
    delta: float = 0.05,
) -> np.ndarray:
    """Arm/time simultaneous radius for a predeclared finite horizon.

    With K arms and at most B pulls, use a union bound over K * B sample
    counts.  Coverage is at least 1-delta under a stationary mean and the known
    conditional sub-Gaussian proxy, including adaptive arm selection/stopping.
    Correlated outcomes need the stated conditional moment bound; observed
    sample variances alone do not establish it.  Zero observations give infinity.
    """
    n = np.asarray(counts, dtype=float)
    if (
        not np.isfinite(n).all() or np.any(n < 0) or np.any(n != np.floor(n))
        or not isinstance(catalogue_size, (int, np.integer)) or isinstance(catalogue_size, bool)
        or catalogue_size < 1
        or not isinstance(max_pulls, (int, np.integer)) or isinstance(max_pulls, bool)
        or max_pulls < 1 or np.any(n > max_pulls)
        or not np.isfinite(noise_proxy_std) or noise_proxy_std < 0
        or not np.isfinite(delta) or not 0 < delta < 1
    ):
        raise ValueError("Valid integer counts, finite proxy, catalogue, horizon and delta required")
    radii = np.full(n.shape, np.inf, dtype=float)
    positive = n > 0
    log_factor = np.log(2.0) + np.log(float(catalogue_size)) + np.log(float(max_pulls)) - np.log(delta)
    radii[positive] = noise_proxy_std * np.sqrt(2.0 * log_factor / n[positive])
    return radii


def _validated_inputs(features, experiments, observation_lower, observation_upper,
                      costs, baseline, targets, structural_bound, return_bounds, tolerance):
    x = np.asarray(features, dtype=float)
    raw_e = np.asarray(experiments)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("A finite, nonempty public feature matrix is required")
    if raw_e.ndim != 1 or not np.issubdtype(raw_e.dtype, np.number):
        raise ValueError("A one-dimensional integer experiment list is required")
    if not np.isfinite(raw_e).all() or np.any(raw_e != np.floor(raw_e)):
        raise ValueError("Experiment indices must be integers")
    e = raw_e.astype(int)
    if len(set(e.tolist())) != len(e) or np.any(e < 0) or np.any(e >= len(x)):
        raise ValueError("Experiment indices must be unique and in the catalogue")
    if not isinstance(baseline, (int, np.integer)) or isinstance(baseline, bool) or not 0 <= baseline < len(x):
        raise ValueError("The baseline must be a catalogue index")
    lower = np.asarray(observation_lower, dtype=float)
    upper = np.asarray(observation_upper, dtype=float)
    if lower.shape != (len(e),) or upper.shape != (len(e),) or not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(lower > upper):
        raise ValueError("Each observed mean needs finite ordered public bounds")
    c = np.asarray(costs, dtype=float)
    if c.shape != (len(x),) or np.isnan(c).any() or np.any(c < 0) or c[baseline] != 0:
        raise ValueError("Known nonnegative deployment costs with zero baseline cost required")
    raw_t = np.arange(len(x)) if targets is None else np.asarray(targets)
    if raw_t.ndim != 1 or not len(raw_t) or not np.issubdtype(raw_t.dtype, np.number) or not np.isfinite(raw_t).all() or np.any(raw_t != np.floor(raw_t)):
        raise ValueError("Unique integer targets including the baseline are required")
    t = raw_t.astype(int)
    if len(set(t.tolist())) != len(t) or np.any(t < 0) or np.any(t >= len(x)) or baseline not in t or not np.isfinite(c[t]).all():
        raise ValueError("Decision targets must be unique, reachable at finite cost, and include baseline")
    if not np.isfinite(structural_bound) or structural_bound < 0 or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("A finite nonnegative residual bound and positive tolerance are required")
    bounds = np.tile([-np.inf, np.inf], (len(x), 1))
    if return_bounds is not None:
        supplied = np.asarray(return_bounds, dtype=float)
        if supplied.shape == (2,):
            supplied = np.tile(supplied, (len(x), 1))
        if supplied.shape != (len(x), 2) or not np.isfinite(supplied).all() or np.any(supplied[:, 0] > supplied[:, 1]):
            raise ValueError("Public return bounds need shape (2,) or (catalogue_size, 2)")
        bounds = supplied.copy()
    return x, e, lower, upper, c, t, bounds


def _solver_diagnostics(result, matrix, rhs, bounds, objective, tolerance):
    info = {"solver_status": int(result.status), "message": str(result.message),
            "iterations": int(getattr(result, "nit", 0)), "formal_arithmetic_verified": False}
    if not result.success:
        return info, False
    v = result.x
    low, high = bounds[:, 0], bounds[:, 1]
    primal = max(0.0, float(np.max(matrix @ v - rhs, initial=0.0)),
                 float(np.max(low[np.isfinite(low)] - v[np.isfinite(low)], initial=0.0)),
                 float(np.max(v[np.isfinite(high)] - high[np.isfinite(high)], initial=0.0)))
    inequality_duals = np.asarray(result.ineqlin.marginals)
    lower_duals = np.asarray(result.lower.marginals)
    upper_duals = np.asarray(result.upper.marginals)
    stationarity = float(np.max(np.abs(objective - matrix.T @ inequality_duals - lower_duals - upper_duals), initial=0.0))
    sign_error = max(0.0, float(np.max(inequality_duals, initial=0.0)),
                     float(np.max(-lower_duals, initial=0.0)), float(np.max(upper_duals, initial=0.0)))
    dual_value = float(rhs @ inequality_duals + low[np.isfinite(low)] @ lower_duals[np.isfinite(low)]
                       + high[np.isfinite(high)] @ upper_duals[np.isfinite(high)])
    gap = abs(float(result.fun) - dual_value)
    scale = 1.0 + float(np.max(np.abs(rhs), initial=0.0)) + abs(float(result.fun))
    valid = bool(np.isfinite([primal, stationarity, gap]).all()
                 and max(primal, stationarity, sign_error, gap) <= tolerance * scale)
    info.update({"max_primal_violation": primal, "dual_stationarity_residual": stationarity,
                 "dual_sign_violation": sign_error, "primal_dual_gap": gap,
                 "primal_objective": float(result.fun), "dual_objective": dual_value,
                 "numerical_checks_passed": valid})
    return info, valid


def identified_intervals(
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
    """Project the compatible full-catalogue value set onto net contrasts.

    Variables are theta and all F_o.  Constraints impose |F-X theta| <= eta,
    public observation boxes and optional public bounds on every return.
    The result is exact as an LP formulation, not as floating arithmetic.

    ``assumptions_established`` asserts the terminal quotient, model bound,
    experimental access, simultaneous observation coverage, deployment costs,
    and any return bounds.  These assumptions do not establish numerical
    correctness. Until the LP results are formally verified, adoption and
    conditional certification are always disabled; numerical intervals and
    the suggested target remain diagnostic only.
    No fixed-design requirement is needed when the boxes cover all adaptively
    observed means jointly.  A residual bound inferred from these same data
    does not establish this contract.

    When ``analytic_observed`` is true, an observed target and baseline with
    point observation boxes have a fixed contrast. After the same feasibility
    check, their bounds are computed directly instead of solving target LPs.
    This is exact in real arithmetic for a nonempty compatible set. Floating
    arithmetic and the feasibility check remain diagnostic, and numerical
    values or tie decisions can differ from LP output near solver tolerances.
    The historical LP-only route remains the default.

    Unlike old targetwise Gaussian radii, the comparators for a dominance claim
    must use the SAME public observation box and residual class.  See the theory
    note for the affine dual and the limits of this comparison.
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
    variable_bounds = np.vstack((np.tile([-np.inf, np.inf], (d, 1)), f_bounds))
    scipy_bounds = [(None if not np.isfinite(lo) else lo, None if not np.isfinite(hi) else hi)
                    for lo, hi in variable_bounds]
    solver_tol = max(1e-10, min(1e-7, tolerance))

    def solve(objective):
        options = {"primal_feasibility_tolerance": solver_tol,
                   "dual_feasibility_tolerance": solver_tol}
        result = linprog(objective, A_ub=matrix, b_ub=rhs, bounds=scipy_bounds,
                         method="highs", options=options)
        initial_status = None
        # Presolve can report infeasibility for an unbounded objective.  A
        # separate zero-objective solve already checks compatibility; retry
        # target failures without presolve rather than inventing finite bounds.
        if result.status in (2, 4) and np.any(objective):
            initial_status = int(result.status)
            result = linprog(objective, A_ub=matrix, b_ub=rhs, bounds=scipy_bounds,
                             method="highs", options={**options, "presolve": False})
        diagnostics, valid = _solver_diagnostics(result, matrix, rhs, variable_bounds, objective, tolerance)
        if initial_status is not None:
            diagnostics["status_before_retry_without_presolve"] = initial_status
        return result, diagnostics, valid

    common = {"selected_index": int(baseline), "suggested_index": int(baseline), "adopted": False,
              "adoption_authorized": False, "conditional_certificate": False,
              "assumptions_established": bool(assumptions_established), "baseline": int(baseline),
              "target_count": len(t), "observation_count": len(e), "structural_bound": float(structural_bound),
              "formal_arithmetic_verified": False, "numerical_tolerance": float(tolerance),
              "intervals_certified": False, "status_certified": False,
              "regret_upper_bound": None, "diagnostic_regret_estimate": None,
              "unsupported_targets": [], "intervals": [],
              "scope": "classical set-membership LP on the declared full-catalogue model; numerical arithmetic",
              "certificate_reason": "Floating-point LP feasibility and bounds are not formally verified; all outputs are diagnostic",
              "comparison_scope": "affine intervals using the same observation box, not different Gaussian uncertainty sets",
              "assumptions": ["fixed terminal continuation and valid organization quotient",
                              "independently established uniform model bound",
                              "joint observation coverage including any adaptive sample counts",
                              "declared experimental access and feasible deployment costs",
                              "established support if public return bounds are supplied"]}
    feasibility, diagnostics, checked = solve(np.zeros(d + n))
    common["feasibility_diagnostics"] = diagnostics
    if feasibility.status == 2:
        return {**common, "status": "inconsistent_model", "reason": "The floating-point solver reported infeasibility; this is not an exact-arithmetic proof"}
    if not feasibility.success or not checked:
        return {**common, "status": "numerical_failure", "reason": "Feasibility was not established numerically"}

    positions = {int(index): i for i, index in enumerate(e)} if analytic_observed else {}
    base_pos = positions.get(int(baseline))
    point_base = base_pos is not None and low[base_pos] == high[base_pos]
    shortcut_count = 0
    rows = []
    any_failure = False
    for target in t:
        if target == baseline:
            rows.append({"target": int(target), "status": "feasible", "lower": 0.0, "upper": 0.0})
            continue
        target_pos = positions.get(int(target))
        if point_base and target_pos is not None and low[target_pos] == high[target_pos]:
            value = float(low[target_pos]) - float(low[base_pos]) - float(c[target])
            if np.isfinite(value):
                # The two observed equalities determine this objective for
                # every member of a nonempty compatible set; no target LP is
                # needed. Feasibility and the arithmetic are still numerical.
                info = {"method": "direct_point_observations", "solver_status": None,
                        "message": "Direct observed contrast; no target LP solved",
                        "checks_scope": "finite direct arithmetic; feasibility checked separately",
                        "formal_arithmetic_verified": False, "numerical_checks_passed": True}
                rows.append({"target": int(target), "status": "feasible", "lower": value,
                             "upper": value, "center": value, "radius": 0.0,
                             "lower_diagnostics": info.copy(), "upper_diagnostics": info.copy()})
                shortcut_count += 1
                continue
        objective = np.zeros(d + n)
        objective[d + target] = 1.0
        objective[d + baseline] = -1.0
        lower_fit, lower_info, lower_ok = solve(objective)
        upper_fit, upper_info, upper_ok = solve(-objective)
        row = {"target": int(target), "lower_diagnostics": lower_info, "upper_diagnostics": upper_info}
        unbounded = [side for side, fit in (("lower", lower_fit), ("upper", upper_fit)) if fit.status == 3]
        other_failure = ((lower_fit.status != 3 and not lower_ok)
                         or (upper_fit.status != 3 and not upper_ok))
        if other_failure:
            row.update(status="numerical_failure", lower=None, upper=None)
            any_failure = True
        elif unbounded:
            row.update(status="unsupported", lower=None, upper=None, unbounded_sides=unbounded)
            common["unsupported_targets"].append(int(target))
        else:
            lower_value = float(lower_fit.fun - c[target])
            upper_value = float(-upper_fit.fun - c[target])
            if lower_value > upper_value + tolerance * (1 + abs(lower_value) + abs(upper_value)):
                row.update(status="numerical_failure", lower=None, upper=None)
                any_failure = True
            else:
                # Preserve an ordered interval despite tiny opposing roundoff.
                lower_value, upper_value = min(lower_value, upper_value), max(lower_value, upper_value)
                row.update(status="feasible", lower=lower_value, upper=upper_value,
                           center=(lower_value + upper_value) / 2.0,
                           radius=max(0.0, (upper_value - lower_value) / 2.0))
        rows.append(row)
    common["intervals"] = rows
    if analytic_observed:
        common["observed_point_shortcuts"] = shortcut_count
    common["covered_target_count"] = sum(row["status"] == "feasible" for row in rows)
    if any_failure:
        return {**common, "status": "numerical_failure", "reason": "At least one target LP failed numerical checks"}

    supported = [row for row in rows if row["status"] == "feasible"]
    best = max(row["lower"] for row in supported)
    # Ties and gains below the declared numerical tolerance favor the baseline.
    suggestion = int(baseline) if best <= tolerance else min(
        row["target"] for row in supported if row["lower"] >= best - tolerance)
    common["suggested_index"] = suggestion
    if not common["unsupported_targets"]:
        selected_lower = next(row["lower"] for row in rows if row["target"] == common["selected_index"])
        common["diagnostic_regret_estimate"] = max(0.0, float(max(row["upper"] for row in rows) - selected_lower))
    return {**common, "status": "unsupported" if common["unsupported_targets"] else "feasible"}

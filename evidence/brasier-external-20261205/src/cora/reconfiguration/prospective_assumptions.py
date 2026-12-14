"""Finite-catalogue H3 diagnostics based on an independent reference bank.

This evaluation-only module must not be used to select probes, tune eta, or
make deployment decisions on the same scenes. The reference bank can be noisy.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog


def diagnose_h3(features, reference_means, structural_bound, reference_radii=None):
    """Minimax additive residual and conservative finite-reference uncertainty.

    If the coordinatewise reference errors are jointly bounded by the supplied
    radii, the true minimax residual differs from its reference estimate by at
    most ``max(reference_radii)``. The classification is conditional on that
    joint event and applies only to this finite catalogue and scene; it cannot
    establish H3 over other scenes or in a physical deployment.
    """
    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or not x.shape[0] or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Features must be a nonempty finite matrix")
    if isinstance(structural_bound, bool) or not np.isscalar(structural_bound) or not np.isfinite(structural_bound) or structural_bound < 0:
        raise ValueError("A finite nonnegative declared structural bound is required")
    result = {"status": "unavailable", "reference_minimax_residual": None,
              "residual_interval": None, "declared_bound": float(structural_bound),
              "scope": "finite catalogue and scene only; H3 is not established generally",
              "uncertainty": "conditional on simultaneous reference error bounds; floating-point LP"}
    if reference_means is None:
        return result
    y = np.asarray(reference_means, dtype=float)
    if y.shape != (len(x),) or not np.isfinite(y).all():
        raise ValueError("One finite reference mean per catalogue state is required")
    if reference_radii is not None:
        radii = np.asarray(reference_radii, dtype=float)
        if radii.shape != y.shape or not np.isfinite(radii).all() or np.any(radii < 0):
            raise ValueError("Reference radii must be finite, nonnegative and cover the catalogue")
    else:
        radii = None
    n, dimension = x.shape
    constraints = np.vstack((np.column_stack((x, -np.ones(n))),
                             np.column_stack((-x, -np.ones(n)))))
    fit = linprog(np.r_[np.zeros(dimension), 1.], A_ub=constraints, b_ub=np.r_[y, -y],
                  bounds=[(None, None)]*dimension+[(0, None)], method="highs")
    if not fit.success or not np.isfinite(fit.x).all():
        result.update(status="numerical_failure", solver_message=str(fit.message))
        return result
    residual = float(np.max(np.abs(y - x @ fit.x[:dimension])))
    result.update(status="uncertain", reference_minimax_residual=residual,
                  solver_status=int(fit.status), formal_arithmetic_verified=False)
    if radii is None:
        result["uncertainty"] = "reference uncertainty unavailable; point estimate is descriptive"
        return result
    error = float(np.max(radii))
    lower, upper = max(0., residual-error), residual+error
    # A small numerical margin avoids classifying rounding error as a violation.
    tolerance = 1e-8 * (1. + residual + float(structural_bound))
    status = ("compatible" if upper <= structural_bound + tolerance else
              "violation" if lower > structural_bound + tolerance else "uncertain")
    result.update(status=status, residual_interval=[lower, upper],
                  maximum_reference_radius=error, numerical_tolerance=tolerance)
    return result

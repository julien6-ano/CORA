"""Affine contrast intervals for public coordinate bounds.

Weights depend on features, observed indices and the declared bounds, never on
the observed means.  The LP is a classical absolute-value epigraph problem.
Its floating-point diagnostics are not an exact-arithmetic certificate.  The
caller must justify the simultaneous observation bounds and residual bound.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def _indices(values, size, name, *, nonempty=False):
    raw = np.asarray(values)
    if (raw.ndim != 1 or not np.issubdtype(raw.dtype, np.number)
            or not np.isfinite(raw).all() or np.any(raw != np.floor(raw))):
        raise ValueError(f"{name} must contain integer indices")
    result = raw.astype(int)
    if (len(set(result.tolist())) != len(result) or np.any(result < 0)
            or np.any(result >= size) or (nonempty and not len(result))):
        raise ValueError(f"{name} must contain unique catalogue indices")
    return result


def affine_box_intervals(features, experiments, means, radii, costs,
                         structural_bound, baseline=0, strategy="optimal",
                         targets=None, *, compact_support=False):
    """Reconstruct gain intervals with one declared simultaneous observation box.

    For each contrast b=e_target-e_baseline, feasible weights satisfy
    X_E.T @ a = X_target-X_baseline.  Their radius is
    ``radii @ abs(a) + structural_bound * sum(abs(P_E @ a-b))``.
    ``optimal`` minimizes this expression by LP and retains feasible direct and
    minimum-norm alternatives as numerical fallbacks.  ``minimum_norm`` uses
    only the minimum Euclidean norm reconstruction, under the SAME box.

    All weight choices precede the use of means.  Lists of weights and radii
    follow ``target_order``.  An unsupported target receives None bounds rather
    than a finite extrapolation.  Suggestions do not authorize deployment.
    The historical full-catalogue LP is the default. ``compact_support=True``
    removes zero residual coordinates; under tied optima its numerical weights
    and decisions may differ, so a study must fix the variant beforehand.
    """
    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("A finite nonempty public feature matrix is required")
    n, dimension = x.shape
    e = _indices(experiments, n, "Experiments")
    if (not isinstance(baseline, (int, np.integer)) or isinstance(baseline, bool)
            or not 0 <= baseline < n):
        raise ValueError("The baseline must be a catalogue index")
    t = _indices(np.arange(n) if targets is None else targets, n,
                 "Targets", nonempty=True)
    if baseline not in t:
        raise ValueError("Targets must include the baseline")
    y = np.asarray(means, dtype=float)
    rho = np.asarray(radii, dtype=float)
    c = np.asarray(costs, dtype=float)
    if y.shape != (len(e),) or not np.isfinite(y).all():
        raise ValueError("Each experiment requires a finite mean")
    if (rho.shape != (len(e),) or not np.isfinite(rho).all()
            or np.any(rho < 0)):
        raise ValueError("Each experiment requires a finite nonnegative radius")
    if (c.shape != (n,) or np.isnan(c).any() or np.any(c < 0)
            or c[baseline] != 0 or not np.isfinite(c[t]).all()):
        raise ValueError("Known nonnegative finite target costs and zero baseline cost required")
    if (np.ndim(structural_bound) != 0 or not np.isfinite(structural_bound)
            or structural_bound < 0):
        raise ValueError("A finite nonnegative structural bound is required")
    if strategy not in ("optimal", "minimum_norm"):
        raise ValueError("Unknown affine reconstruction strategy")
    if type(compact_support) is not bool:
        raise ValueError("compact_support must be a boolean")
    eta = float(structural_bound)
    m = len(e)
    tolerance = 1e-8
    positions = {int(index): j for j, index in enumerate(e)}
    # P_E a - (e_target-e_baseline) is zero outside E ∪ {target,baseline}.
    # Its epigraph therefore needs at most m+2 coordinates, not n. Cache the
    # sparse LP by support size; only the right-hand side changes per target.
    programs = {}
    full_support = None if compact_support else {index: index for index in range(n)}

    def support(target):
        if not compact_support:
            return full_support
        indices = dict(positions)
        for index in (int(baseline), int(target)):
            if index not in indices:
                indices[index] = len(indices)
        return indices

    def program(size, indices):
        if size not in programs:
            identity = sparse.eye(m, format="csc")
            embed = sparse.csc_matrix((np.ones(m),
                ([indices[int(index)] for index in e], np.arange(m))), shape=(size, m))
            zeros = sparse.csc_matrix((m, size))
            matrix = sparse.vstack((
                sparse.hstack((identity, -identity, zeros)),
                sparse.hstack((-identity, -identity, zeros)),
                sparse.hstack((embed, sparse.csc_matrix((size, m)), -sparse.eye(size))),
                sparse.hstack((-embed, sparse.csc_matrix((size, m)), -sparse.eye(size))),
            ), format="csc")
            equality = sparse.hstack((sparse.csc_matrix(x[e].T),
                                      sparse.csc_matrix((dimension, m + size))), format="csc")
            programs[size] = (matrix, equality, np.r_[np.zeros(m), rho, np.full(size, eta)],
                              [(None, None)] * m + [(0, None)] * (m + size))
        return programs[size]

    def details(a, target):
        indices = support(target)
        mismatch = np.zeros(len(indices))
        mismatch[[indices[int(index)] for index in e]] = a
        mismatch[indices[target]] -= 1.0
        mismatch[indices[int(baseline)]] += 1.0
        statistical = float(rho @ np.abs(a))
        amplification = float(np.abs(mismatch).sum())
        return statistical + eta * amplification, statistical, amplification

    fixed = []
    diagnostics = []
    fallback = False
    for target in t:
        target = int(target)
        d = x[target] - x[baseline]
        a = np.linalg.lstsq(x[e].T, d, rcond=1e-12)[0]
        residual = float(np.max(np.abs(x[e].T @ a - d), initial=0.0))
        allowed = tolerance * (1.0 + float(np.max(np.abs(d), initial=0.0)))
        diagnostic = {"target": target, "equality_residual": residual,
                      "tolerance": allowed, "formal_arithmetic_verified": False}
        if residual > allowed:
            fixed.append(None)
            diagnostics.append({**diagnostic, "status": "unidentifiable"})
            continue
        if target == baseline:
            a = np.zeros(m)
            diagnostics.append({**diagnostic, "status": "baseline", "chosen": "zero"})
            fixed.append(a)
            continue
        choice = "minimum_norm"
        if strategy == "optimal" and m:
            candidates = [(details(a, target)[0], choice, a)]
            if target in e and baseline in e:
                direct = np.zeros(m)
                direct[np.flatnonzero(e == target)[0]] += 1.0
                direct[np.flatnonzero(e == baseline)[0]] -= 1.0
                candidates.append((details(direct, target)[0], "direct", direct))
            indices = support(target)
            b = np.zeros(len(indices))
            b[indices[target]] += 1.0
            b[indices[int(baseline)]] -= 1.0
            matrix, equality, objective, bounds = program(len(indices), indices)
            fit = linprog(objective, A_ub=matrix, b_ub=np.r_[np.zeros(2*m), b, -b],
                          A_eq=equality, b_eq=d, bounds=bounds, method="highs")
            diagnostic.update({"solver_status": int(fit.status), "message": str(fit.message),
                               "converged": bool(fit.success)})
            if fit.success:
                candidate = fit.x[:m]
                error = float(np.max(np.abs(x[e].T @ candidate - d), initial=0.0))
                if np.isfinite(candidate).all() and error <= allowed:
                    candidates.append((details(candidate, target)[0], "linear_program", candidate))
                    diagnostic["solver_objective"] = float(fit.fun)
                    diagnostic["solver_equality_residual"] = error
                else:
                    diagnostic["converged"] = False
            if not diagnostic["converged"]:
                fallback = True
            _, choice, a = min(candidates, key=lambda candidate: candidate[0])
        diagnostic.update({"status": "feasible", "chosen": choice,
                           "equality_residual": float(np.max(np.abs(x[e].T @ a - d), initial=0.0))})
        diagnostics.append(diagnostic)
        fixed.append(a)

    # Outcomes first enter the estimator here, after every weight is fixed.
    intervals = []
    for target, a in zip(t, fixed):
        target = int(target)
        if a is None:
            intervals.append({"target": target, "identifiable": False,
                              "center": None, "radius": None, "lower": None,
                              "upper": None, "weights": None,
                              "statistical_radius": None, "bias_amplification": None})
            continue
        radius, statistical, amplification = details(a, target)
        center = float(a @ y - c[target])
        if target == baseline:
            center = radius = statistical = amplification = 0.0
        intervals.append({"target": target, "identifiable": True, "center": center,
                          "radius": radius, "lower": center-radius, "upper": center+radius,
                          "weights": a.tolist(), "statistical_radius": statistical,
                          "bias_amplification": amplification})
    eligible = [row for row in intervals if row["identifiable"]]
    best = max(row["lower"] for row in eligible)
    suggested = (int(baseline) if best <= tolerance else
                 min(row["target"] for row in eligible if row["lower"] >= best-tolerance))
    unsupported = [row["target"] for row in intervals if not row["identifiable"]]
    status = "partial" if unsupported else ("ok_with_solver_fallback" if fallback else "ok")
    result = {"status": status, "strategy": strategy, "intervals": intervals,
            "target_order": t.tolist(), "experiment_order": e.tolist(),
            "weights": [row["weights"] for row in intervals],
            "radii": [row["radius"] for row in intervals],
            "suggested_index": suggested, "selected_index": suggested,
            "unsupported_targets": unsupported, "solver_diagnostics": diagnostics,
            "weights_use_means": False, "formal_arithmetic_verified": False,
            "adoption_authorized": False,
            "scope": "Numerical affine reconstruction conditional on the declared simultaneous coordinate bounds and uniform model residual bound."}
    if compact_support:
        result["compact_support"] = True
    return result

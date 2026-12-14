"""Small, exact, conditional affine witnesses; this module never authorizes adoption.

Inputs are interpreted exactly as supplied, including the binary rational represented
by a float. See docs/cora_temoin_affine_exact.md for assumptions and limitations.
"""

from decimal import Decimal
from fractions import Fraction
from numbers import Integral, Real
import math

import numpy as np

MAX_ORGANIZATIONS = 128
MAX_FEATURES = 32
MAX_PROBES = 32
MAX_INPUT_BITS = 2048


def _rational(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number, not a boolean")
    if isinstance(value, Fraction):
        result = value
    elif isinstance(value, Integral):
        result = Fraction(int(value))
    elif isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"{name} must be finite")
        result = Fraction(value)
    elif isinstance(value, Real) and hasattr(value, "as_integer_ratio"):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        result = Fraction(*value.as_integer_ratio())
    else:
        raise ValueError(f"{name} must be an exact or floating-point number")
    if max(abs(result.numerator).bit_length(), result.denominator.bit_length()) > MAX_INPUT_BITS:
        raise ValueError(f"{name} exceeds the input bit limit")
    return result


def _index(value, count, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer index")
    value = int(value)
    if not 0 <= value < count:
        raise ValueError(f"{name} is outside the catalogue")
    return value


def _sequence(value, name):
    try:
        return list(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a sequence") from exc


def _solution(features, probes, target, baseline):
    """Solve X_E.T a = x_target - x_baseline by exact elimination."""
    m = len(probes)
    matrix = [
        [features[i][j] for i in probes]
        + [features[target][j] - features[baseline][j]]
        for j in range(len(features[0]))
    ]
    row = 0
    pivots = []
    for col in range(m):
        pivot = next((r for r in range(row, len(matrix)) if matrix[r][col]), None)
        if pivot is None:
            continue
        matrix[row], matrix[pivot] = matrix[pivot], matrix[row]
        scale = matrix[row][col]
        matrix[row] = [v / scale for v in matrix[row]]
        for r in range(len(matrix)):
            if r != row and matrix[r][col]:
                scale = matrix[r][col]
                matrix[r] = [v - scale * p for v, p in zip(matrix[r], matrix[row])]
        pivots.append((row, col))
        row += 1
        if row == len(matrix):
            break
    if any(not any(r[:m]) and r[m] for r in matrix):
        return None
    weights = [Fraction(0) for _ in probes]
    for r, col in pivots:
        weights[col] = matrix[r][m]
    return weights


def exact_affine_witness(features, probes, observations, radii, eta, baseline, target, cost):
    """Compute one conditional lower bound, or fail closed if not identifiable.

    This checks arithmetic only. It does not check physical, statistical, or
    path assumptions, and it never authorizes deployment.
    """
    rows = _sequence(features, "features")
    if not 1 <= len(rows) <= MAX_ORGANIZATIONS:
        raise ValueError("unsupported number of organizations")
    x = []
    width = None
    for row in rows:
        entries = _sequence(row, "feature row")
        if width is None:
            width = len(entries)
            if not 1 <= width <= MAX_FEATURES:
                raise ValueError("unsupported number of features")
        if len(entries) != width:
            raise ValueError("feature rows must have the same length")
        values = [_rational(v, "feature") for v in entries]
        if any(v not in (0, 1) for v in values):
            raise ValueError("features must be strictly binary")
        x.append(values)
    baseline = _index(baseline, len(x), "baseline")
    target = _index(target, len(x), "target")
    probes = _sequence(probes, "probes")
    if len(probes) > MAX_PROBES:
        raise ValueError("unsupported number of probes")
    probes = [_index(i, len(x), "probe") for i in probes]
    if len(set(probes)) != len(probes):
        raise ValueError("probe indices must be distinct")
    observations = _sequence(observations, "observations")
    radii = _sequence(radii, "radii")
    if len(observations) != len(probes) or len(radii) != len(probes):
        raise ValueError("observations and radii must match the probes")
    y = [_rational(v, "observation") for v in observations]
    rho = [_rational(v, "radius") for v in radii]
    eta = _rational(eta, "eta")
    cost = _rational(cost, "cost")
    if any(v < 0 for v in rho) or eta < 0 or cost < 0:
        raise ValueError("radii, eta and cost must be nonnegative")
    if target == baseline and cost:
        raise ValueError("the status quo must have zero declared cost")

    result = {
        "target": target,
        "baseline": baseline,
        "status": "unidentifiable",
        "weights": None,
        "center": None,
        "noise_radius": None,
        "model_amplification": None,
        "model_radius": None,
        "lower": None,
        "upper": None,
        "hypotheses_verified": False,
        "observation_coverage_verified": False,
        "cost_and_path_verified": False,
        "adoption_authorized": False,
        "operational_certificate": False,
    }
    a = _solution(x, probes, target, baseline)
    if a is None:
        return result
    # The coefficient of each residual is accumulated by catalogue index so
    # that overlap between probes, target and baseline cancels exactly.
    residual_coefficients = {i: weight for i, weight in zip(probes, a)}
    residual_coefficients[target] = residual_coefficients.get(target, Fraction(0)) - 1
    residual_coefficients[baseline] = residual_coefficients.get(baseline, Fraction(0)) + 1
    amplification = sum(map(abs, residual_coefficients.values()), Fraction(0))
    noise = sum((abs(w) * r for w, r in zip(a, rho)), Fraction(0))
    model = eta * amplification
    center = sum((w * v for w, v in zip(a, y)), Fraction(0)) - cost
    result.update(
        status="finite",
        weights=[str(w) for w in a],
        center=str(center),
        noise_radius=str(noise),
        model_amplification=str(amplification),
        model_radius=str(model),
        lower=str(center - noise - model),
        upper=str(center + noise + model),
    )
    return result

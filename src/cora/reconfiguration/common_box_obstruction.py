"""A constant-model witness for vacuous positive-gain certificates.

This diagnostic uses only coordinate-wise observation boxes and known costs.
It does not check physical or statistical assumptions or authorize deployment.
"""
from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import math
from numbers import Integral, Real


def _fraction(value, name):
    if isinstance(value, bool) or not isinstance(value, (Real, Decimal, Fraction)):
        raise ValueError(f'{name} must be a finite number')
    if not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    # Decimal input preserves the exact decimal number in an archived JSON.
    return Fraction(str(value))


def constant_model_obstruction(features, experiments, means, radii, costs, baseline, targets,
                               *, support=None):
    """Find an exact constant-model witness inside every probe box.

    An explicit feature column equal to one is required. If the intersection
    of all probe boxes (and the optional common support) is nonempty, a
    constant value in that intersection has residual zero for every catalogue
    row. Hence any gain lower bound valid for the model and boxes is at most
    minus the target's nonnegative cost for every structural bound >= 0.

    An empty intersection is inconclusive, not proof of a positive gain. The
    theorem does not apply to a method with more informative paired boxes or
    additional structural constraints. Exact rational arithmetic applies only
    to the supplied decimal data, not their physical/statistical provenance.
    """
    x = list(map(list, features))
    if not x or not x[0] or any(len(row) != len(x[0]) for row in x):
        raise ValueError('features must be a nonempty rectangular matrix')
    for row in x:
        for value in row:
            _fraction(value, 'feature')
    columns = [j for j in range(len(x[0])) if all(row[j] == 1 for row in x)]
    if not columns:
        raise ValueError('an exact all-ones feature column is required')
    n = len(x)
    def checked_indices(values, name):
        values = list(values)
        if (not values or any(isinstance(v, bool) or not isinstance(v, Integral)
                              or v < 0 or v >= n for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(f'{name} must be unique valid indices')
        return values
    e, t = checked_indices(experiments, 'experiments'), checked_indices(targets, 'targets')
    if (isinstance(baseline, bool) or not isinstance(baseline, Integral)
            or baseline not in e or baseline not in t):
        raise ValueError('baseline must be a probe and a target')
    if len(means) != len(e) or len(radii) != len(e) or len(costs) != n:
        raise ValueError('invalid observation or cost dimensions')
    y = [_fraction(v, 'mean') for v in means]
    rho = [_fraction(v, 'radius') for v in radii]
    if any(v < 0 for v in rho):
        raise ValueError('radii must be nonnegative')
    target_costs = {i: _fraction(costs[i], 'target cost') for i in t}
    if target_costs[baseline] != 0 or any(v < 0 for v in target_costs.values()):
        raise ValueError('target costs must be nonnegative and baseline cost zero')
    lo, hi = max(a-b for a, b in zip(y, rho)), min(a+b for a, b in zip(y, rho))
    if support is not None:
        if len(support) != 2:
            raise ValueError('support must have two endpoints')
        a, b = (_fraction(v, 'support') for v in support)
        if a > b:
            raise ValueError('support endpoints are reversed')
        lo, hi = max(lo, a), min(hi, b)
    exists = lo <= hi
    return {'constant_witness_exists': exists, 'constant_feature_column': columns[0],
            'intersection_lower_exact': str(lo), 'intersection_upper_exact': str(hi),
            'witness_exact': str((lo+hi)/2) if exists else None,
            'no_strict_positive_certificate_from_boxes': exists,
            'adoption_authorized': False,
            'scope': 'Only the supplied coordinate boxes, additive model and nonnegative costs; '
                     'not paired constraints or physical/statistical validation.'}

"""Exploratory affine CORA intervals with paired predictable bounds.

Weights are chosen using public design inputs before examining returns. This
module supplies numerical proposals only; assumptions and floating-point
arithmetic are not verified and no deployment is authorized.
"""
from __future__ import annotations

import math
import numpy as np

from .paired_affine import paired_affine_intervals
from .predictable_paired_confidence import predictable_paired_intervals


def predictable_paired_affine_intervals(features, experiments, returns, costs, structural_bound,
                                         baseline=0, targets=None, delta=.05):
    """Bound fixed affine reconstructions of net gains on common episode streams.

    Every tested probe return is [0,1]-bounded on the same episode keys. Each
    fixed weighted contrast needs a constant conditional mean across episode
    columns; different probes may have different means. The bound does not assume that
    untested target returns are in [0,1]. Each target has a fixed weight vector
    and a separate predictable weighted mean. A union bound over the complete
    target family handles simultaneous selection. Model residual bounds, costs
    and fixed horizon are external assumptions.
    """
    x = np.asarray(features, dtype=float)
    z = np.asarray(returns, dtype=float)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError('features must be a finite matrix')
    if (z.ndim != 2 or z.shape[0] != len(experiments) or z.shape[1] < 2
            or not np.isfinite(z).all() or np.any((z < 0) | (z > 1))):
        raise ValueError('returns must be a finite experiment-by-episode matrix in [0,1]')
    if (isinstance(delta, (bool, np.bool_)) or not isinstance(delta, (int, float, np.number))
            or not math.isfinite(float(delta)) or not 0 < float(delta) < 1):
        raise ValueError('delta must be finite and in (0,1)')
    if (isinstance(baseline, (bool, np.bool_)) or not isinstance(baseline, (int, np.integer))
            or not 0 <= baseline < len(x)):
        raise ValueError('Invalid baseline')
    t = list(range(len(x))) if targets is None else list(targets)
    if (not t or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
                     or not 0 <= v < len(x) for v in t)
            or len(set(t)) != len(t) or baseline not in t):
        raise ValueError('targets must be unique valid indices and include the baseline')
    # A dummy bank ensures neither observed returns nor their variances can
    # affect the coefficient solver. The same public design is used by the
    # existing paired affine benchmark.
    fixed = paired_affine_intervals(x, experiments, np.zeros_like(z), costs, structural_bound,
                                    baseline=baseline, targets=t, delta=delta, method='bernstein')
    m = max(1, len(t) - 1)
    c = np.asarray(costs, dtype=float)
    out = []
    for row in fixed['intervals']:
        target = row['target']
        if not row['identifiable']:
            out.append({'target': target, 'identifiable': False, 'weights': None,
                        'lower': None, 'upper': None})
            continue
        a = np.asarray(row['weights'], dtype=float)
        lo_support, hi_support = float(np.minimum(a, 0).sum()), float(np.maximum(a, 0).sum())
        width = hi_support - lo_support
        structural = float(structural_bound) * float(row['bias_amplification'])
        if width == 0:
            stat_lo = stat_hi = weighted_center = 0.
        else:
            y = (a @ z - lo_support) / width
            if not np.isfinite(y).all() or np.any((y < 0) | (y > 1)):
                raise ValueError('weighted outcomes fall outside their numerical support')
            # The synthetic difference y-(1-y)=2y-1 maps back to y inside
            # predictable_paired_intervals. It is not a new experiment.
            bound = predictable_paired_intervals(np.vstack((1. - y, y)), 0, float(delta) / m)
            if bound['empty'][0]:
                raise RuntimeError('Empty predictable interval')
            stat_lo = lo_support + width * (float(bound['lower'][0]) + 1.) / 2.
            stat_hi = lo_support + width * (float(bound['upper'][0]) + 1.) / 2.
            weighted_center = lo_support + width * (float(bound['center'][0]) + 1.) / 2.
        # A target that was not tested need not have returns in [0,1] under
        # the supplied assumptions. Do not intersect with a physical range
        # unless a global target-support assumption is separately established.
        lower = stat_lo - float(c[target]) - structural
        upper = stat_hi - float(c[target]) + structural
        if target == baseline:
            lower = upper = weighted_center = structural = stat_lo = stat_hi = 0.
        if lower > upper:
            raise RuntimeError('Empty intersection of assumed physical and reconstructed bounds')
        out.append({'target': target, 'identifiable': True, 'weights': row['weights'],
                    'weighted_center': weighted_center - float(c[target]),
                    'statistical_lower': stat_lo, 'statistical_upper': stat_hi,
                    'lower': lower, 'upper': upper, 'structural_radius': structural,
                    'bias_amplification': row['bias_amplification']})
    eligible = [r for r in out if r['identifiable']]
    best = max(r['lower'] for r in eligible)
    chosen = int(baseline) if best <= 1e-8 else min(r['target'] for r in eligible if r['lower'] >= best - 1e-8)
    return {'intervals': out, 'suggested_index': chosen, 'family_size': m, 'episodes': z.shape[1],
            'delta': float(delta), 'weights_use_outcomes': False, 'horizon_fixed_in_advance_required': True,
            'formal_arithmetic_verified': False, 'adoption_authorized': False,
            'scope': ('Numerical fixed-horizon simultaneous family conditional on H3, tested probe returns '
                      'in [0,1] and a constant conditional mean per weighted contrast over episodes; graph costs are supplied. '
                      'No support bound is assumed for untested targets.')}

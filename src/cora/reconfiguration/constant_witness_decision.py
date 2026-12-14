"""Conservative decision shortcut based on an explicit constant witness.

This module handles only the coordinate-box compatible set implemented by
``identified_intervals``.  It does not evaluate paired or other coupled
constraints, establish physical/statistical assumptions, compute intervals,
or authorize deployment.
"""
from __future__ import annotations

import numpy as np

from cora.reconfiguration.identified_set import _validated_inputs


def constant_witness_decision(
    features, experiments, observation_lower, observation_upper, costs,
    baseline=0, targets=None, structural_bound=0.0, *, return_bounds=None,
    coordinate_boxes_only=False,
):
    """Try to prove that the status quo maximizes a conservative lower bound.

    The caller must explicitly assert that the compatible set contains only
    the additive residual model, the supplied coordinate-wise observations
    and the supplied public return bounds.  The proof does not apply when a
    paired observation, parameter constraint, or other restriction is added.

    Inputs undergo the same binary64 conversion and validation as the LP.
    A finite endpoint of the intersection is itself used as the witness;
    no midpoint, sum, or subtraction is needed, even for extreme floats.
    When all constraints admit a constant catalogue and a feature column is
    exactly one, each target's compatible-set lower gain is at most minus its
    nonnegative cost.  The status quo has lower gain zero, so a selector with
    status-quo-first tie breaking retains it.  Empty probe lists are allowed.

    ``witness`` is an exact algebraic observation about the binary64 inputs,
    not a numerical LP result or evidence that assumptions H1--H5 hold.  The
    returned proposal never authorizes deployment, and no intervals, regret
    bound, or LP status are fabricated.  If the shortcut is not justified,
    ``inconclusive`` returns no suggested index so a caller can use the normal
    solver instead.
    """
    base = {
        'status': 'inconclusive',
        'suggested_index': None,
        'adoption_authorized': False,
        'conditional_certificate': False,
        'formal_arithmetic_verified': False,
        'intervals': None,
        'regret_upper_bound': None,
        'scope': ('Only the supplied binary64 coordinate boxes, additive '
                  'residual model and public support; no coupled constraints '
                  'or physical/statistical validation.'),
    }
    if not isinstance(coordinate_boxes_only, (bool, np.bool_)) or not coordinate_boxes_only:
        return {**base, 'reason': 'coordinate-box-only scope was not explicitly asserted'}
    try:
        x, e, low, high, _, _, support = _validated_inputs(
            features, experiments, observation_lower, observation_upper, costs,
            baseline, targets, structural_bound, return_bounds, 1e-8,
        )
    except (ValueError, TypeError, OverflowError) as exc:
        return {**base, 'reason': f'invalid projection inputs: {exc}'}

    columns = np.flatnonzero(np.all(x == 1.0, axis=0))
    if not len(columns):
        return {**base, 'reason': 'no exact all-ones feature column'}

    # All support rows matter, including unobserved, non-target organizations.
    lo = max(float(np.max(low, initial=-np.inf)),
             float(np.max(support[:, 0], initial=-np.inf)))
    hi = min(float(np.min(high, initial=np.inf)),
             float(np.min(support[:, 1], initial=np.inf)))
    if lo > hi:
        return {**base, 'reason': 'constant-value intersection is empty'}
    witness = lo if np.isfinite(lo) else hi if np.isfinite(hi) else 0.0
    if not np.isfinite(witness):
        return {**base, 'reason': 'no finite witness found'}
    return {
        **base,
        'status': 'witness',
        'suggested_index': int(baseline),
        'constant_feature_column': int(columns[0]),
        'constant_value': float(witness),
        'probe_count': int(len(e)),
        'reason': ('A compatible constant model makes every target lower gain '
                   'nonpositive; the status quo has gain zero.'),
    }

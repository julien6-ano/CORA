"""Opt-in constant-witness and lower-only decision cascade.

Both branches are limited to CORA's coordinate-box compatible set. Neither
branch authorizes deployment or produces upper intervals or regret bounds.
"""
from __future__ import annotations

import numpy as np

from .constant_witness_decision import constant_witness_decision
from .identified_lower import identified_lower_decision
from .identified_set import _validated_inputs


def lower_decision_cascade(
    features, experiments, observation_lower, observation_upper, costs,
    baseline=0, targets=None, structural_bound=0.0, *, assumptions_established=False,
    return_bounds=None, tolerance=1e-8, analytic_observed=False, coordinate_boxes_only=False,
):
    """Propose the status quo from a constant witness or solve lower LPs.

    ``coordinate_boxes_only=True`` is an explicit caller assertion that the
    additive residual model, supplied coordinate-wise observations and public
    return bounds are the complete compatible set. Paired, coupled, parameter
    or other constraints are unsupported. A false or absent assertion is
    rejected rather than silently dropping constraints.

    A constant model consistent with all boxes proves, in exact arithmetic,
    that every target's minimum net gain is at most minus its nonnegative
    cost. The status quo has lower gain zero and wins ties. This shortcut
    does not calculate individual minima or LP statuses. If no such witness
    is found, the lower-only LP API supplies a numerical suggestion instead.
    Upper bounds and regret are never computed. The two branches can differ
    from the full floating-point solver near numerical tolerances or failures.
    Neither validates H1--H5, provides a formal numerical certificate, nor
    authorizes deployment; the deployed selection remains the status quo.
    """
    if not isinstance(coordinate_boxes_only, (bool, np.bool_)) or not coordinate_boxes_only:
        raise ValueError("coordinate_boxes_only must be explicitly true; coupled constraints are unsupported")
    if not isinstance(assumptions_established, (bool, np.bool_)):
        raise ValueError("assumptions_established must be an explicit boolean")
    if not isinstance(analytic_observed, (bool, np.bool_)):
        raise ValueError("analytic_observed must be an explicit boolean")
    # Validate all inputs before the witness; otherwise a successful shortcut
    # could bypass the lower solver's validation of tolerance, costs or support.
    _validated_inputs(features, experiments, observation_lower, observation_upper,
                      costs, baseline, targets, structural_bound, return_bounds, tolerance)
    witness = constant_witness_decision(
        features, experiments, observation_lower, observation_upper, costs,
        baseline=baseline, targets=targets, structural_bound=structural_bound,
        return_bounds=return_bounds, coordinate_boxes_only=True,
    )
    if witness['status'] == 'witness':
        return {
            'mode': 'constant_witness', 'decision_route': 'constant_witness',
            'status': 'witness', 'baseline': int(baseline),
            'selected_index': int(baseline), 'suggested_index': int(baseline),
            'adopted': False, 'adoption_authorized': False,
            'conditional_certificate': False, 'assumptions_established': bool(assumptions_established),
            'formal_arithmetic_verified': False, 'lower_bounds_certified': False,
            'status_certified': False, 'upper_bounds_computed': False,
            'lower_bounds': None, 'intervals': None, 'unsupported_targets': None,
            'regret_upper_bound': None, 'diagnostic_regret_estimate': None,
            'witness_value': witness['constant_value'],
            'constant_feature_column': witness['constant_feature_column'],
            'scope': witness['scope'],
            'reason': witness['reason'],
            'limitations': ['individual lower bounds, upper bounds and LP statuses are not computed',
                            'model, observation boxes, graph and costs require separate justification'],
        }
    if witness['status'] != 'inconclusive':
        raise ValueError('Unexpected constant-witness status')
    result = identified_lower_decision(
        features, experiments, observation_lower, observation_upper, costs,
        baseline=baseline, targets=targets, structural_bound=structural_bound,
        assumptions_established=assumptions_established, return_bounds=return_bounds,
        tolerance=tolerance, analytic_observed=analytic_observed,
    )
    return {**result, 'decision_route': 'lower_projection', 'intervals': None,
            'constant_witness_reason': witness.get('reason')}

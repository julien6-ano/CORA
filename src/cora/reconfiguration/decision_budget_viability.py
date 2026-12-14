"""Preflight a fixed-design observation budget without collecting data.

This detects one source of vacuity in the current isolated worker. It is not
a power calculation, a proof of physical support, or permission to deploy.
"""
from __future__ import annotations

import math
from fractions import Fraction

from .isolated_budget import fixed_design_radii


def _always_overlap(radii):
    first, second = sorted(radii)[:2]
    # A floating-point addition can round a sum just below one up to one.
    # Compare the exact values of the computed floats to avoid asserting a
    # universal intersection on that basis. This does not certify the
    # computation of the original floating-point radii themselves.
    return Fraction.from_float(first) + Fraction.from_float(second) >= 1


def _minimum_uniform_repetitions(probes, delta):
    # Check the *implemented* floating-point radius at the boundary, rather
    # than round a near-integer logarithm in the optimistic direction.
    estimate = max(1, int(math.floor(2 * math.log(2 * probes / delta))))
    while fixed_design_radii([estimate] * probes, delta)[0] >= .5:
        estimate += 1
    while estimate > 1 and fixed_design_radii([estimate - 1] * probes, delta)[0] < .5:
        estimate -= 1
    return estimate


def _minimum_even_allocation(probes, delta, uniform_upper):
    # Keep the number of probes fixed and follow the worker's allocation:
    # the first remainder probes, including the status quo, get one extra.
    # The sum of the two smallest radii is nonincreasing in the budget.
    lower, upper = probes, probes * uniform_upper
    while lower < upper:
        middle = (lower + upper) // 2
        base, extra = divmod(middle, probes)
        counts = [base + (i < extra) for i in range(probes)]
        if _always_overlap(fixed_design_radii(counts, delta)):
            lower = middle + 1
        else:
            upper = middle
    return lower


def assess_worker_budget(accessible_count, decision_episodes, delta):
    """Detect an unconditional overlap of every possible observation box.

    The fixed-design CORA and best-observed workers test
    ``min(episodes, accessible_count)`` organizations and allocate repetitions
    as evenly as possible. Their boxes use the shared Hoeffding radii of
    :func:`fixed_design_radii`. This does not describe the query allocation of
    adaptive bandits or the status-quo method.

    If the two smallest radii sum to at least 1, every possible collection of
    normalized means in [0,1] has a common point in the support. Every pair of
    boxes then intersects, as does each box with the support; intervals in one
    dimension satisfy the pairwise-intersection property. A constant additive
    model is compatible for all nonnegative model bounds. Hence any gain lower
    bound valid over that whole compatible class is nonpositive when costs are
    nonnegative. This conclusion requires an intercept and uses coordinate
    boxes only; paired constraints, extra information, or another noise model
    can invalidate the obstruction. It applies to lower bounds valid over that
    class, including CORA and best-observed LCB; best-observed mean need not
    abstain. A positive conclusion is never asserted.

    ``minimum_uniform_repetitions_to_remove_half_radius_obstruction`` is for
    the fixed number of probes in this report, and merely makes each radius
    smaller than one half. It does not show that the selector will improve or
    that this number is a minimum for an unequal allocation. All calculations
    use the worker's floating-point radii; no formal arithmetic is claimed.
    The separate ``minimum_evenly_allocated_episodes_for_same_probe_count``
    uses the worker's rule for distributing a possible remainder. It assumes
    the number of probes stays fixed; in an actual run the worker may expand
    that number when the episode budget increases.
    """
    if type(accessible_count) is not int or not 2 <= accessible_count <= 256:
        raise ValueError('Between 2 and 256 accessible organizations are required')
    if type(decision_episodes) is not int or not 2 <= decision_episodes <= 5_000_000:
        raise ValueError('Between 2 and 5,000,000 decision episodes are required')
    if (isinstance(delta, bool) or not isinstance(delta, (int, float))
            or not math.isfinite(delta) or not 0 < delta < 1):
        raise ValueError('delta must be finite and in (0,1)')

    probes = min(decision_episodes, accessible_count)
    base, extra = divmod(decision_episodes, probes)
    counts = [base + (i < extra) for i in range(probes)]
    radii = fixed_design_radii(counts, delta)
    first, second = sorted(radii)[:2]
    repetitions = _minimum_uniform_repetitions(probes, delta)
    even_allocation = _minimum_even_allocation(probes, delta, repetitions)
    return {
        'probes': probes,
        'decision_episodes': decision_episodes,
        'counts': counts,
        'delta': float(delta),
        'radii': radii,
        'two_smallest_radii_sum': first + second,
        'two_smallest_radii_sum_exact_for_computed_floats': str(
            Fraction.from_float(first) + Fraction.from_float(second)),
        'all_possible_normalized_boxes_overlap': _always_overlap(radii),
        'minimum_uniform_repetitions_to_remove_half_radius_obstruction': repetitions,
        'uniform_episodes_for_same_probe_count': probes * repetitions,
        'minimum_evenly_allocated_episodes_for_same_probe_count': even_allocation,
        'interpretation': ('Only coordinate boxes, common support [0,1], an additive intercept '
                           'and nonnegative costs. Overlap rules out a uniformly valid strictly '
                           'positive gain lower bound; no overlap does not establish a gain.'),
        'numerical_arithmetic_formally_verified': False,
        'physical_or_statistical_assumptions_verified': False,
        'adoption_authorized': False,
    }

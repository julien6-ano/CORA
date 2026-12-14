"""Conditional rational planning for small binary-feature catalogues.

This module verifies arithmetic on the supplied data.  It does not establish
the physical or statistical assumptions and never authorizes a deployment.
"""
from heapq import heappop, heappush

from .exact_affine_witness import _index, _rational, _sequence, exact_affine_witness


MAX_EDGES = 4096


def exact_affine_plan(features, probes, observations, radii, eta, baseline, targets, edges):
    """Select a reachable target by exact rational lower bounds.

    Each edge is ``(source, target, nonnegative_cost)``. All input numbers,
    including floats, are interpreted as their exact supplied values. Returned
    bounds are conditional on the supplied model and observation bounds, and
    returned paths are conditional on the completeness of the declared graph.
    Free coefficients in each reconstruction are set to zero. If both target
    and baseline are tested, the direct contrast is also considered. The
    planner need not choose the same target as an optimized reconstruction.
    """
    features = [_sequence(row, 'feature row') for row in _sequence(features, 'features')]
    probes = _sequence(probes, 'probes')
    observations = _sequence(observations, 'observations')
    radii = _sequence(radii, 'radii')
    targets = _sequence(targets, 'targets')
    edges = _sequence(edges, 'edges')
    # Validate all model inputs, even when no non-baseline target is reachable.
    baseline_witness = exact_affine_witness(features, probes, observations, radii,
                                            eta, baseline, baseline, 0)
    count = len(features)
    baseline = _index(baseline, count, 'baseline')
    targets = [_index(t, count, 'target') for t in targets]
    if len(set(targets)) != len(targets):
        raise ValueError('target indices must be distinct')
    if len(edges) > MAX_EDGES:
        raise ValueError('unsupported number of edges')
    adjacency = [[] for _ in features]
    for edge in edges:
        parts = _sequence(edge, 'edge')
        if len(parts) != 3:
            raise ValueError('each edge must contain source, target and cost')
        source = _index(parts[0], count, 'edge source')
        target = _index(parts[1], count, 'edge target')
        cost = _rational(parts[2], 'edge cost')
        if cost < 0:
            raise ValueError('edge costs must be nonnegative')
        adjacency[source].append((target, cost))

    # Dijkstra over exact rationals. Strict updates keep parents acyclic even
    # with zero-cost edges, including zero-cost cycles.
    distances = [None] * count
    parents = [None] * count
    distances[baseline] = _rational(0, 'zero')
    heap = [(distances[baseline], baseline)]
    while heap:
        distance, source = heappop(heap)
        if distance != distances[source]:
            continue
        for target, cost in sorted(adjacency[source]):
            candidate = distance + cost
            if distances[target] is None or candidate < distances[target]:
                distances[target] = candidate
                parents[target] = source
                heappush(heap, (candidate, target))

    witnesses = {baseline: baseline_witness}
    statuses = {}
    for target in sorted(set(targets) | {baseline}):
        if distances[target] is None:
            statuses[target] = 'unreachable'
            continue
        if target != baseline:
            witnesses[target] = exact_affine_witness(
                features, probes, observations, radii, eta, baseline, target, distances[target])
            # A direct contrast cancels model error even when the particular
            # solution returned by elimination does not use the target probe.
            # Both candidates use the same simultaneous observation box.
            if baseline in probes and target in probes:
                first, second = probes.index(baseline), probes.index(target)
                center = (_rational(observations[second], 'observation')
                          - _rational(observations[first], 'observation') - distances[target])
                noise = _rational(radii[first], 'radius') + _rational(radii[second], 'radius')
                direct_lower = center - noise
                witness = witnesses[target]
                if witness['status'] != 'finite' or direct_lower > _rational_string(witness['lower']):
                    weights = ['0'] * len(probes)
                    weights[first], weights[second] = '-1', '1'
                    witness.update(status='finite', weights=weights, center=str(center),
                                   noise_radius=str(noise), model_amplification='0',
                                   model_radius='0', lower=str(direct_lower),
                                   upper=str(center + noise))
        statuses[target] = witnesses[target]['status']

    selected = baseline
    best_lower = _rational(0, 'status quo lower bound')
    for target in sorted(witnesses):
        witness = witnesses[target]
        if witness['status'] != 'finite':
            continue
        lower = _rational_string(witness['lower'])
        if lower > best_lower:
            selected, best_lower = target, lower
    path = [selected]
    while path[-1] != baseline:
        path.append(parents[path[-1]])
    path.reverse()
    return {
        'proposed_index': selected,
        'proposed_path': path,
        'proposed_path_cost': str(distances[selected]),
        'conditional_lower_bound': str(best_lower),
        'target_status': statuses,
        'witnesses': witnesses,
        'hypotheses_verified': False,
        'observation_coverage_verified': False,
        'graph_and_costs_verified': False,
        'adoption_authorized': False,
        'operational_certificate': False,
    }


def _rational_string(value):
    # Witness output is generated internally by Fraction.__str__, not user text.
    from fractions import Fraction
    return Fraction(value)

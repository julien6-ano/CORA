"""Checks for the bounded synthetic comparison, not for physical validity."""

from fractions import Fraction
from itertools import product
import math
import time

import pytest

from cora.reconfiguration.exact_affine_witness import exact_affine_witness
from scripts.benchmark_factorial_star import (DeadlineExceeded, benchmark, exhaustive_lower,
                                              make_case, measure, optimized_lower)


@pytest.mark.parametrize('seed', [1, 20261212, 51357])
def test_streaming_and_optimized_match_independent_affine_witnesses(seed):
    groups = 3
    case = make_case(groups, seed)
    states = list(product((0, 1), repeat=groups))
    features = [[1, *state] for state in states]
    probes = [i for i, state in enumerate(states) if sum(state) <= 1]
    obs = [case['baseline'] if not any(states[i]) else
           case['observations'][states[i].index(1)][0] for i in probes]
    radii = [case['baseline_radius'] if not any(states[i]) else
             case['radii'][states[i].index(1)][0] for i in probes]
    bounds = []
    for i, state in enumerate(states):
        cost = sum((case['costs'][g][0] for g, value in enumerate(state) if value), Fraction(0))
        witness = exact_affine_witness(features, probes, obs, radii, case['eta'], 0, i, cost)
        bounds.append(Fraction(witness['lower']))
    assert exhaustive_lower(case, time.perf_counter() + 1) == max(bounds)
    assert optimized_lower(case, time.perf_counter() + 1) == max(bounds)


def test_deadline_is_recorded_without_value_or_claim_of_equality():
    case = make_case(3, 0)
    with pytest.raises(DeadlineExceeded):
        exhaustive_lower(case, time.perf_counter() - 1)
    timeout = measure(exhaustive_lower, case, 1e-12, memory=True)
    assert timeout['status'] == 'deadline' and timeout['value'] is None
    report = benchmark([3], seed=0, cap_seconds=1e-12, repetitions=1)
    assert report['status'] == 'partial'
    assert not report['results'][0]['all_complete_and_equal']


@pytest.mark.parametrize('cap', [0, -1, 3, math.inf, math.nan, True])
def test_cap_is_finite_positive_and_bounded(cap):
    with pytest.raises(ValueError):
        benchmark([3], seed=0, cap_seconds=cap, repetitions=1)


def test_small_report_records_measurement_limits_and_source_hashes():
    report = benchmark([2], seed=0, cap_seconds=1, repetitions=1)
    row = report['results'][0]
    assert report['status'] == 'complete' and row['all_complete_and_equal']
    assert row['probe_count'] == 3 and row['implicit_catalogue'] == 4
    assert row['timing_runs']['optimized'][0]['value'] == row['timing_runs']['enumerated'][0]['value']
    assert row['memory_runs']['optimized']['peak_python_bytes'] is not None
    assert all(len(value) == 64 for value in report['source_sha256'].values())
    assert any('not an end-to-end' in text for text in report['caveats'])

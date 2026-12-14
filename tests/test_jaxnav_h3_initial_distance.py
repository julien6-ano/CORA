"""Checks for a calibration-only, post-hoc geometry diagnostic."""
from itertools import permutations

import numpy as np
import pytest

from cora.reconfiguration.identified_set import identified_intervals
from scripts.analyze_jaxnav_h3_initial_distance import conformal_rank, initial_distance, summarize


def test_geometry_uses_initial_intergroup_distances_and_checks_shape():
    positions = np.array([[0, 0], [0, 4], [0, 8], [2, 0], [5, 4], [5, 8]], dtype=float)
    assert initial_distance(positions) == pytest.approx(2.)
    assert initial_distance(positions + [100, -20]) == pytest.approx(2.)
    with pytest.raises(ValueError, match='positions'):
        initial_distance(np.zeros((5, 2)))
    positions[0, 0] = np.nan
    with pytest.raises(ValueError, match='positions'):
        initial_distance(positions)


def test_rank_matches_exact_small_exchangeable_coverage_and_never_uses_bad_ranks():
    # Under every ordering of three calibration scores and one future score,
    # selecting rank ceil(4 * .75) covers exactly three quarters of cases.
    covered = 0
    for ordering in permutations(range(4)):
        result = conformal_rank(ordering[:3], '0.25')
        covered += ordering[3] <= result['threshold']
    assert covered == 18
    assert conformal_rank([.1, .2], '0.1') == {'n': 2, 'rank': 3, 'threshold': None}
    with pytest.raises(ValueError, match='scores'):
        conformal_rank([0., float('nan')], '0.1')


def test_group_counts_and_cut_are_derived_from_positions_not_scores():
    rows = [{'seed': i, 'distance': d, 'score_upper': s}
            for i, (d, s) in enumerate([(1., .1), (2., .4), (2.1, .2), (3., .3)])]
    summary = summarize(rows, 2., ['0.5'])['0.5']
    assert summary['pooled'] == {'n': 4, 'rank': 3, 'threshold': .3}
    assert summary['stratified']['near'] == {'n': 2, 'rank': 2, 'threshold': .4}
    assert summary['stratified']['far'] == {'n': 2, 'rank': 2, 'threshold': .3}
    rows.append(rows[0])
    with pytest.raises(ValueError, match='duplicate'):
        summarize(rows, 2., ['0.5'])


def test_looser_residual_bound_expands_compatible_set_not_the_reverse():
    # An independently checkable monotonicity example.  This says nothing
    # about which of the two bounds is statistically valid for a subgroup.
    features = np.array([[1., 0., 0.], [1., 1., 0.],
                         [1., 0., 1.], [1., 1., 1.]])
    probes, means = [0, 1, 2], np.array([.1, .4, .4])
    options = dict(baseline=0, targets=[0, 1, 2, 3], assumptions_established=False)
    tight = identified_intervals(features, probes, means, means, np.zeros(4),
                                 structural_bound=.1, **options)
    loose = identified_intervals(features, probes, means, means, np.zeros(4),
                                 structural_bound=.3, **options)
    assert tight['status'] == loose['status'] == 'feasible'
    a = {row['target']: row for row in tight['intervals']}
    b = {row['target']: row for row in loose['intervals']}
    for target in range(4):
        assert b[target]['lower'] <= a[target]['lower'] + 1e-8
        assert b[target]['upper'] >= a[target]['upper'] - 1e-8

"""Check the exact graph projection against an independently formulated LP."""
from fractions import Fraction

import numpy as np
import pytest
from scipy.optimize import linprog

from scripts.audit_jaxnav_conditional_graph import exact_intervals


STATES = [[0, 0], [0, 1], [1, 0], [1, 1]]
FEATURES = [[1] + [int(s[0] == j) for j in range(1, 6)]
            + [int(s[1] == j) for j in range(1, 6)] for s in STATES]


def lp_projection(target, sign):
    """Independent theta/F-variable LP, not the graph construction."""
    x = np.asarray(FEATURES, float)
    matrix = np.c_[-x, np.eye(4)]
    e = [0, 1, 2]
    observed = np.c_[np.zeros((3, 11)), np.eye(4)[e]]
    A = np.vstack([matrix, -matrix])
    b = np.full(8, .05)
    c = np.zeros(15)
    c[11 + target], c[11] = sign, -sign
    result = linprog(c, A_ub=A, b_ub=b, A_eq=observed, b_eq=[.5, .8, .4],
                     bounds=[(None, None)]*15, method='highs')
    assert result.success
    return result.fun


def test_projection_matches_independent_linear_program():
    result = exact_intervals(STATES, FEATURES, [0, 1, 2], [.5, .8, .4],
                             .05, 0, range(4), [0, .1, .2, .3])
    low, high = result[3]
    assert low == Fraction(-3, 10)
    assert high == Fraction(1, 10)
    assert float(low) == pytest.approx(lp_projection(3, 1) - .3, abs=1e-10)
    assert float(high) == pytest.approx(-lp_projection(3, -1) - .3, abs=1e-10)
    assert result[1] == (Fraction(1, 5), Fraction(1, 5))


def test_disconnected_target_is_refused():
    with pytest.raises(ValueError, match='unbounded'):
        exact_intervals(STATES, FEATURES, [0, 1], [.5, .8], .05,
                        0, [0, 3], [0, .1, .2, .3])


def test_incompatible_observations_are_refused():
    with pytest.raises(ValueError, match='incompatible'):
        exact_intervals(STATES, FEATURES, [0, 1, 2, 3], [0, 0, 0, 1],
                        0, 0, range(4), [0, .1, .2, .3])


def test_wrong_feature_coding_is_refused():
    altered = [row.copy() for row in FEATURES]
    altered[2][0] = 0
    with pytest.raises(ValueError, match='reference coding'):
        exact_intervals(STATES, altered, [0, 1, 2], [.5, .8, .4],
                        .05, 0, range(4), [0, .1, .2, .3])

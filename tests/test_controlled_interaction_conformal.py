import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linprog

spec = importlib.util.spec_from_file_location('controlled_interaction_conformal', Path(__file__).resolve().parents[1] / 'scripts/controlled_interaction_conformal.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_score_is_minimax_additive_residual():
    for seed in range(10):
        _, a, truth, _ = m.world(seed, .15)
        # Independent LP min t subject to |Xb - y| <= t.
        constraints = np.r_[np.c_[m.X, -np.ones(4)], np.c_[-m.X, -np.ones(4)]]
        result = linprog([0.,0.,0.,1.], A_ub=constraints, b_ub=np.r_[truth,-truth], bounds=[(None,None)]*3+[(0,None)],method='highs')
        assert result.success
        assert m.structural_score(truth) == pytest.approx(abs(a))
        assert m.structural_score(truth) == pytest.approx(result.fun)


def test_nonzero_interaction_witness_certifies_better_than_observed():
    _, a, truth, noise = m.world(510000, .03)
    result = m.choose(truth, noise, 0., 16, .03)
    assert a != 0
    assert result['h3_holds'] and result['noise_box_event'] and result['coverage']
    assert result['methods']['cora'] == 3
    assert result['strictly_certified_better_than_all_tested']
    assert result['gains'][3] > max(result['gains'][i] for i in m.E)


def test_quantile_and_disjoint_sampling():
    assert m.conformal_quantile(list(range(100)), .1) == 90
    assert np.isinf(m.conformal_quantile([1.], .1))
    with pytest.raises(ValueError):
        m.conformal_quantile([], .1)
    assert not set(range(410000, 410100)).intersection(range(510000, 510100))

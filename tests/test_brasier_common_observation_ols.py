import numpy as np
import pytest
from analyze_brasier_common_observation_ols import choose_from_same_observations


def geometry():
    x=np.vstack((np.eye(11), np.r_[1.,1.,np.zeros(9)]))
    costs=np.zeros(12)
    observed=np.tile(np.linspace(.05,.45,11)[:,None],(1,256))
    return x,costs,observed


def test_ols_uses_exactly_common_observation_means_and_known_costs():
    x,costs,obs=geometry()
    result=choose_from_same_observations(x,costs,0,list(range(12)),list(range(11)),obs)
    theta=np.linalg.lstsq(x[:11],obs.mean(axis=1),rcond=None)[0]
    assert result['same_observation_ols']==int(np.argmax(x@theta-costs))
    assert result['queries_per_method']==2816 and result['ols_rank']==11
    assert 'not RAGE' in result['scope']
    costs[11]=2.
    shifted=choose_from_same_observations(x,costs,0,list(range(12)),list(range(11)),obs)
    assert shifted['same_observation_ols']!=11


def test_no_inaccessible_reference_values_accepted_and_support_checked():
    x,costs,obs=geometry()
    with pytest.raises(ValueError,match='same-observation bank'):
        choose_from_same_observations(x,costs,0,list(range(12)),list(range(11)),np.ones((12,256)))
    obs[0,0]=1.01
    with pytest.raises(ValueError,match='same-observation bank'):
        choose_from_same_observations(x,costs,0,list(range(12)),list(range(11)),obs)


def test_target_outside_measurement_span_rejected():
    x,costs,obs=geometry()
    x=np.column_stack((x, np.r_[np.zeros(11),1.]))
    with pytest.raises(ValueError,match='outside|not identifiable'):
        choose_from_same_observations(x,costs,0,list(range(12)),list(range(11)),obs)

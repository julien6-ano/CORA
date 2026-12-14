import numpy as np
import pytest
from replay_brasier_external_baselines import make_observer, assess, paired_radius, encode_states


def test_observer_respects_pool_and_uses_global_key_index():
    bank=np.array([[.1,.2,.3],[.4,.5,.6]])
    observe=make_observer(bank,[5,9])
    assert observe(5,0)==.1
    assert observe(9,1)==.5
    with pytest.raises(ValueError): observe(7,1)
    with pytest.raises(ValueError): observe(5,3)


def test_reference_evaluation_oracle_cancels_in_regret_difference():
    ref=np.full((36,4096),.5)
    ref[1]=.6
    ref[2]=.7
    costs=np.zeros(36)
    choices={'conditioned':1,'rage_budgeted':2,'alieva_single_phase':2,'od_linbai':1,'sequential_halving':0}
    result=assess(choices,ref,costs,0,list(range(36)),[0,1])
    assert np.isclose(result['pairwise']['rage_budgeted']['cora_minus_comparator_regret'],.1)
    assert result['pairwise']['od_linbai']['interval_simultaneous_reference_only']==[0.,0.]
    assert result['methods']['rage_budgeted']['untested_in_CORA_plan']
    with pytest.raises(ValueError): assess(choices,ref[:,:2],costs,0,list(range(36)),[0,1])


def test_constant_reference_difference_has_finite_width():
    a=np.full(100,.8);b=np.full(100,.7)
    assert paired_radius(a,b,.05)>0
    assert np.count_nonzero(encode_states([(a,b) for a in range(6) for b in range(6)]).sum(axis=1)==0)==1

import numpy as np
import pytest
from cora.reconfiguration.external_jaxnav_comparison import guarded_observer, run_fixed, run_capped_rage


def sample():
    # 2x2 additive geometry, baseline and one untestable organization.
    return {'features':[[1.,0.,0.],[1.,0.,1.],[1.,1.,0.],[1.,1.,1.]],
            'accessible':[0,1,2], 'targets':[0,1,2,3], 'baseline':0,
            'counts':[4,4,4,0], 'costs':[0.,0.1,0.1,0.2]}


def test_guard_rejects_inaccessible_wrong_order_over_budget():
    q,log=guarded_observer(lambda i,s:float(i),[0,1],budget=1)
    with pytest.raises(ValueError):q(2,0)
    with pytest.raises(ValueError):q(0,1)
    assert q(1,0)==1.
    with pytest.raises(ValueError):q(0,1)
    assert log==[{'index':1,'step':0,'value':1.}]


def test_fixed_only_observes_requested_values_and_selects_additive_target():
    plan=sample(); truth=[0.,1.,2.,3.]
    seen=[]
    def observe(i,step):
        assert i in plan['accessible'];seen.append(i);return truth[i]
    out=run_fixed(plan,1e-8,observe)
    assert out['cora']==3
    assert out['same_data_ols']==3
    assert out['best_observed']==2
    assert len(seen)==12 and 3 not in seen
    assert out['same_data_ols_rank']==3


def test_fixed_can_use_direct_observed_contrasts_without_changing_decision():
    plan = sample()
    truth = [0., 1., 2., 3.]
    full = run_fixed(plan, 1e-8, lambda i, _: truth[i])
    fast = run_fixed(plan, 1e-8, lambda i, _: truth[i], analytic_observed=True)
    assert fast['cora'] == full['cora']
    assert fast['cora_status'] == full['cora_status']
    assert fast['queries'] == full['queries']
    for left, right in zip(full['cora_intervals'], fast['cora_intervals']):
        assert left['target'] == right['target'] and left['status'] == right['status']
        assert left['lower'] == pytest.approx(right['lower'], abs=1e-8)
        assert left['upper'] == pytest.approx(right['upper'], abs=1e-8)


def test_rage_never_observes_inaccessible_and_budget_is_exact():
    plan=sample();seen=[]
    def observe(i,step):
        assert i in plan['accessible'];seen.append(i);return [0.,1.,2.,999.][i]
    result=run_capped_rage(plan,observe)
    assert len(seen)==12 and 3 not in seen
    assert result['selected'] in plan['targets']
    assert result['truncated'] and not result['certificate']


def test_fixed_rejects_inaccessible_probe_even_if_callback_allows():
    plan=sample();plan['counts']=[3,3,3,3]
    with pytest.raises(ValueError):run_fixed(plan,0.,lambda i,s:0.)


def test_alieva_single_phase_respects_access_budget_and_identifiability():
    from cora.reconfiguration.external_jaxnav_comparison import run_alieva_single_phase
    plan=sample();seen=[]
    def observe(i,step):
        assert i in plan['accessible'];seen.append(i);return [0.,1.,2.,999.][i]
    result=run_alieva_single_phase(plan,observe)
    assert len(seen)==12 and 3 not in seen
    assert result['selected']==3
    assert result['experimental_rank']==3 and not result['certificate']


def test_complete_100_rejects_restricted_pool():
    from cora.reconfiguration.external_jaxnav_comparison import run_complete_budget_100
    with pytest.raises(ValueError):run_complete_budget_100(sample(),1.,lambda i,s:0.)


def test_256_wrappers_reject_restricted_target_pool():
    from cora.reconfiguration.external_jaxnav_comparison import run_complete_budget_256, run_zhu_budget_256
    with pytest.raises(ValueError):run_complete_budget_256(sample(),1.,lambda i,s:0.)
    calls=[]
    with pytest.raises(ValueError):run_zhu_budget_256(sample(),lambda i,s:calls.append(i) or 0.)
    assert calls==[]


def jaxnav_like_full():
    states=[(i,j) for i in range(6) for j in range(6) if i<2 or j<2]
    features=[[1.]+[float(i==k) for k in range(1,6)]+[float(j==k) for k in range(1,6)] for i,j in states]
    assert len(states)==20
    return {'features':features,'accessible':list(range(20)),'targets':list(range(20)),
            'baseline':0,'costs':[0.]*20}


def test_256_complete_budget_and_zhu_full_access():
    from cora.reconfiguration.external_jaxnav_comparison import run_complete_budget_256,run_zhu_budget_256
    plan=jaxnav_like_full();truth=np.asarray(plan['features'])@np.arange(11,dtype=float)
    observed=lambda i,step:truth[i]
    cora=run_complete_budget_256(plan,1e-7,observed)
    zhu=run_zhu_budget_256(plan,observed)
    assert len(cora['queries'])==256 and len(zhu['queries'])<=256
    assert cora['cora']==int(np.argmax(truth)) and cora['cora_status']=='feasible'
    assert zhu['selected'] in plan['targets'] and not zhu['certificate']
    assert {q['index'] for q in cora['queries']}==set(plan['targets'])

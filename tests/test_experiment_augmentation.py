"""Primal/dual witnesses and independent enumeration, without simulators."""
from itertools import product
from dataclasses import replace
import numpy as np
import pytest
from cora.constrained.features import BlockFeatures
from cora.reconfiguration.augmentation import AugmentationProblem,ambiguity,precision,augment


def problem(**changes):
    values=dict(features=np.eye(3),available=(0,1,2),targets=(0,1,2),initial_counts=np.zeros(3,dtype=int),
                experiment_costs=[1.,2.,3.],noise_proxies=[0.,0.,0.],precision=0.,structural_bound=.2)
    return AugmentationProblem(**{**values,**changes})


def test_modulus_matches_analytic_two_block_amplification_and_worlds():
    states=tuple(s for s in product(range(3),repeat=2) if s not in ((0,1),(1,0)))
    x=BlockFeatures((3,3)).matrix(states);e=tuple(states.index(s) for s in ((0,0),(2,0),(0,2),(1,2),(1,1)))
    p=problem(features=x,available=e,targets=(0,states.index((2,1))),initial_counts=np.zeros(7,int),
              experiment_costs=np.ones(7),noise_proxies=np.zeros(7),precision=.8,structural_bound=.15)
    result=ambiguity(p);assert result['max_radius']==pytest.approx(.9)
    witness=result['witnesses'][0];a=np.array(witness['world_plus']);b=np.array(witness['world_minus'])
    np.testing.assert_allclose(a[list(e)],b[list(e)],atol=1e-9)
    assert witness['diameter']==pytest.approx(1.8)
    assert result['impossible_at_any_replication']
    assert augment(p)['status']=='impossible_available_pool'


def test_unobservable_direction_is_unbounded_even_without_structural_error():
    p=problem(available=(0,1),structural_bound=0.)
    a=ambiguity(p)
    assert a['unsupported_targets']==[2]
    w=next(w for w in a['witnesses'] if w['target']==2)
    assert w['unbounded'];np.testing.assert_allclose(np.array(w['world_plus'])[:2],0,atol=1e-10)


def test_exact_reference_matches_independent_subset_enumeration():
    p=problem(initial_counts=np.array([1,0,0]),experiment_costs=[9.,2.,5.])
    result=augment(p,max_added_queries=3)
    expected=[]
    for n in product(range(4),repeat=3):
        if sum(n)>3:continue
        # For independent identity coordinates and eta>0, every nonbaseline
        # target requires an observation, with exact noiseless precision.
        total=p.initial_counts+np.array(n)
        if np.all(total>0):expected.append(np.array(n)@p.experiment_costs)
    assert result['additional_cost']==min(expected)==7.
    assert result['optimality_claimed'] and result['status']=='optimal_on_finite_grid'


def test_finite_noise_grid_matches_closed_form_direct_contrasts():
    p=problem(features=np.eye(2),available=(0,1),targets=(0,1),initial_counts=np.zeros(2,int),
              experiment_costs=[1.,2.],noise_proxies=[.1,.2],precision=.8,structural_bound=10.)
    expected=[]
    for n0,n1 in product(range(7),repeat=2):
        if not n0 or not n1 or n0+n1>6:continue
        radius=np.sqrt(2*np.log(4/.05))*(.1/np.sqrt(n0)+.2/np.sqrt(n1))
        if radius<=.8:expected.append(n0+2*n1)
    r=augment(p,max_added_queries=6,max_configurations=1000)
    assert r['additional_cost']==min(expected)
    assert r['precision']['max_radius']<=.8


def test_search_limit_never_claims_infeasibility_or_optimality():
    r=augment(problem(),max_added_queries=10,max_configurations=1)
    assert r['status']=='unresolved_search_limit';assert not r['optimality_claimed']
    r=augment(problem(),max_added_queries=2)
    assert r['status']=='infeasible_finite_grid';assert not r['optimality_claimed']


def test_existing_observations_cost_nothing_and_unavailable_cannot_be_added():
    p=problem(initial_counts=np.ones(3,int),available=(0,))
    r=augment(p);assert r['additional_cost']==0.;assert r['allocation']==[1,1,1]
    p=replace(p,initial_counts=np.array([0,1,0]))
    assert augment(p)['status']=='impossible_available_pool'


def test_greedy_has_no_optimality_claim_and_invalid_inputs_rejected():
    r=augment(problem(),strategy='greedy');assert r['status']=='feasible_heuristic';assert not r['optimality_claimed']
    with pytest.raises(ValueError):problem(experiment_costs=[0,1,1])
    with pytest.raises(ValueError):problem(initial_counts=[0.,0.,0.])
    with pytest.raises(ValueError):problem(available=(0,0))
    with pytest.raises(ValueError):problem(precision=-1)
    with pytest.raises(ValueError):precision(problem(),np.array([-1,0,0]))


def test_indirect_probe_meets_precision_at_less_cost_than_direct_target():
    states=tuple(s for s in product(range(3),repeat=2) if s not in ((0,1),(1,0)))
    x=BlockFeatures((3,3)).matrix(states);e=tuple(states.index(s) for s in ((0,0),(2,0),(0,2),(1,2),(1,1)))
    counts=np.zeros(7,int);counts[list(e)]=1
    target=states.index((2,1));indirect=states.index((2,2));costs=np.ones(7);costs[indirect]=.7;costs[target]=2.
    p=problem(features=x,available=(indirect,target),targets=(0,target),initial_counts=counts,
              experiment_costs=costs,noise_proxies=np.zeros(7),precision=.8,structural_bound=.15)
    assert precision(p)['max_radius']==pytest.approx(.9)
    r=augment(p,max_added_queries=2,max_configurations=100)
    assert r['status']=='optimal_on_finite_grid' and r['additional_cost']==pytest.approx(.7)
    assert r['allocation'][indirect]==1 and r['allocation'][target]==0
    assert r['precision']['max_radius']==pytest.approx(.6)

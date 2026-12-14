"""Exact small-case deductive checks, independent of any simulator or oracle fit."""
from itertools import product
import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.sparse.csgraph import shortest_path
from cora.constrained.features import BlockFeatures
from cora.constrained.identifiability import bipartite_diagnostics
from cora.reconfiguration import Edge,block_moves,shortest_plans,reconstruction,certify


def test_all_two_by_three_supports_match_signed_component_characterization():
    states=tuple(product(range(2),range(3)));f=BlockFeatures((2,3)).matrix(states)
    for mask in range(1,2**len(states)):
        e=[i for i in range(len(states)) if mask>>i&1]
        rec=reconstruction(f,e,np.eye(len(e)))
        assert rec['identifiable'].tolist()==bipartite_diagnostics((2,3),states,e)['contrast_identifiable']


def test_sharp_structural_coefficient_including_observation_target_overlap():
    states=tuple(product(range(3),repeat=2));f=BlockFeatures((3,3)).matrix(states)
    e=[0,2,5,4,6];rec=reconstruction(f,e,np.eye(len(e)))
    assert rec['identifiable'].all()
    for t in range(len(f)):
        c=rec['residual_weights'][t];eta=.3;r=eta*np.sign(c)
        actual=rec['weights'][t]@r[e]-r[t]+r[0]
        assert actual==pytest.approx(eta*rec['bias_amplification'][t])
        lp=linprog(-c,bounds=[(-eta,eta)]*len(f),method='highs')
        assert -lp.fun==pytest.approx(actual)
    # An already directly observed target need not have the generic ||a||_1+2
    # bias; cancellation across the same entity must be retained.
    e=list(range(len(f)));rec=reconstruction(np.eye(len(f)),e,np.eye(len(e)))
    assert np.max(rec['bias_amplification'])<1e-10


def test_joint_covariance_cancels_shared_noise_in_contrasts():
    f=np.eye(3);common=100.*np.ones((3,3));idiosyncratic=np.eye(3)*.1
    rec=reconstruction(f,[0,1,2],common+idiosyncratic)
    assert rec['variance_proxy'][1]==pytest.approx(.2)
    assert rec['variance_proxy'][2]==pytest.approx(.2)
    assert rec['variance_proxy'][0]==0
    with pytest.raises(ValueError,match='semidefinite'):reconstruction(f,[0,1,2],-np.eye(3))


def test_joint_proxy_rejects_large_scale_asymmetry_and_indefiniteness():
    features = np.eye(2)
    asymmetric = np.array([[1e8, 1e8 + 499.], [1e8 - 499., 1e8 - .001]])
    with pytest.raises(ValueError, match='Symmetric'):
        reconstruction(features, [0, 1], asymmetric)
    symmetric_indefinite = (asymmetric + asymmetric.T) / 2
    with pytest.raises(ValueError, match='semidefinite'):
        reconstruction(features, [0, 1], symmetric_indefinite)


@pytest.mark.parametrize('scale', [1e-24, 1e-12, 1., 1e12])
def test_joint_proxy_rejects_indefiniteness_relative_to_its_scale(scale):
    features = np.eye(2)
    for covariance in (-scale*np.eye(2), scale*np.array([[1., 2.], [2., 1.]])):
        with pytest.raises(ValueError, match='semidefinite'):
            reconstruction(features, [0, 1], covariance)


def test_small_asymmetry_is_checked_relative_to_scale():
    # This asymmetry was below the former absolute 1e-10 cutoff, while being
    # much larger than the entries of the matrix itself.
    covariance = np.array([[1e-12, 1e-11], [0., 1e-12]])
    with pytest.raises(ValueError, match='Symmetric'):
        reconstruction(np.eye(2), [0, 1], covariance)


def test_roundoff_asymmetry_is_reported_and_adjustment_does_not_shrink_proxy():
    from fractions import Fraction
    from cora.reconfiguration.certificates import _design

    covariance = np.array([[1., .2], [np.nextafter(.2, np.inf), 1.]])
    _, _, effective, shift, asymmetry = _design(np.eye(2), [0, 1], 0, covariance)
    assert asymmetry > 0 and shift > 0
    # Check Loewner dominance over the exact symmetric part of the supplied
    # floating-point matrix, using rational arithmetic for this 2x2 case.
    f = Fraction.from_float
    d00 = f(effective[0, 0]) - f(covariance[0, 0])
    d11 = f(effective[1, 1]) - f(covariance[1, 1])
    d01 = f(effective[0, 1]) - (f(covariance[0, 1]) + f(covariance[1, 0])) / 2
    assert d00 > 0 and d11 > 0 and d00 * d11 >= d01 * d01
    rec = reconstruction(np.eye(2), [0, 1], covariance)
    assert rec['noise_proxy_psd_shift'] == shift
    assert rec['noise_proxy_asymmetry'] == asymmetry


def test_zero_singular_and_symmetric_subnormal_proxies_are_preserved_or_inflated():
    from cora.reconfiguration.certificates import _design, bias_aware_reconstruction

    features = np.eye(3)
    indices = [0, 1, 2]
    zero = np.zeros((3, 3))
    zero_rec = reconstruction(features, indices, zero)
    assert zero_rec['noise_proxy_psd_shift'] == 0.
    assert np.all(zero_rec['variance_proxy'] == 0.)

    tiny = np.nextafter(0., 1.)
    subnormal = np.eye(3) * tiny
    _, _, effective, shift, asymmetry = _design(features, indices, 0, subnormal)
    assert shift == asymmetry == 0.
    np.testing.assert_array_equal(effective, subnormal)
    assert reconstruction(features, indices, subnormal)['variance_proxy'][1] > 0.

    singular = np.ones((3, 3))
    _, _, effective, shift, asymmetry = _design(features, indices, 0, singular)
    assert shift >= 0. and asymmetry == 0.
    assert np.linalg.eigvalsh(effective).min() >= 0.
    assert np.all(np.diag(effective) >= np.diag(singular))
    for strategy in ('variance', 'bias_aware'):
        result = certify(features, indices, [0., 1., 2.], singular, [0., 0., 0.],
                         structural_bound=.1, design_fixed_before_outcomes=True,
                         assumptions_established=True, reconstruction_strategy=strategy)
        assert result['noise_proxy_psd_shift'] == shift
        assert result['noise_proxy_asymmetry'] == 0.
        assert not result['adoption_authorized']
        for weights, proxy in zip(result['weights'], result['variance_proxy']):
            assert proxy == pytest.approx(max(0., weights @ effective @ weights), abs=1e-15)
    biased = bias_aware_reconstruction(features, indices, singular, structural_bound=.1)
    assert biased['noise_proxy_psd_shift'] == shift


def test_unobservable_target_refuses_global_certificate_and_finite_interval():
    f=BlockFeatures((2,2)).matrix(tuple(product(range(2),repeat=2)))
    r=certify(f,[0,1],[0,2],np.eye(2)*.001,np.zeros(4),design_fixed_before_outcomes=True,assumptions_established=True)
    assert r['unsupported_targets']==[2,3]
    assert r['regret_upper_bound'] is None
    assert r['intervals'][2]['lower'] is None
    assert r['proposed_index']==1 and r['selected_index']==0
    assert not r['adoption_authorized'] and not r['conditional_certificate']


def test_no_adaptive_design_or_estimated_proxy_laundering():
    with pytest.raises(ValueError,match='Adaptive'):certify(np.eye(2),[0,1],[0,1],np.eye(2),[0,0])
    with pytest.raises(ValueError,match='explicit boolean'):
        certify(np.eye(2),[0,1],[0,1],np.eye(2),[0,0],
                design_fixed_before_outcomes=True,assumptions_established='true')
    r=certify(np.eye(2),[0,1],[0,1],np.eye(2),[0,0],design_fixed_before_outcomes=True)
    assert r['conditional_certificate'] is False


@pytest.mark.parametrize('bad_experiments,bad_targets', [
    ([.9, 1.9], [0, 1]), ([True, False], [0, 1]), ([0, True], [0, 1]),
    ([0, 1], [0., 1.9]), ([0, 1], [False, True]), ([0, 1], [0, True]),
])
def test_certificate_rejects_noninteger_and_boolean_indices(bad_experiments, bad_targets):
    with pytest.raises(ValueError, match='integer catalogue indices'):
        certify(np.eye(3), bad_experiments, [0., 1.], np.eye(2), [0., 0., 0.],
                targets=bad_targets, design_fixed_before_outcomes=True)


def test_certificate_rejects_fractional_and_boolean_baseline():
    for baseline in (.5, True):
        with pytest.raises(ValueError, match='integer baseline'):
            certify(np.eye(2), [0, 1], [0., 1.], np.eye(2), [0., 0.],
                    baseline=baseline, design_fixed_before_outcomes=True)


def test_valid_target_can_be_unreachable_and_joint_moves_are_not_invented():
    states=((0,0),(1,1),(1,2),(2,1),(2,2))
    single=shortest_plans(len(states),block_moves(states,1),0)
    assert single['reachable'].tolist()==[0]
    joint=shortest_plans(len(states),block_moves(states,2),0)
    assert len(joint['reachable'])==len(states)
    assert joint['plans'][4]==[0,4] and joint['costs'][4]==2
    with pytest.raises(ValueError,match='finite-cost'):certify(np.eye(5),[0],np.array([0]),np.eye(1),single['costs'],design_fixed_before_outcomes=True)


def test_shortest_plans_rejects_noninteger_and_boolean_vertices():
    for initial in (.5, True):
        with pytest.raises(ValueError, match='initial entity'):
            shortest_plans(2, [], initial)
    for edge in (Edge(0., 1, 1.), Edge(0, .5, 1.), Edge(False, 1, 1.)):
        with pytest.raises(ValueError, match='endpoints'):
            shortest_plans(2, [edge], 0)


def test_indexed_single_block_moves_match_pairwise_definition():
    rng = np.random.default_rng(72459)
    catalog = list(product(range(3), repeat=4))
    for size in (1, 7, 30, len(catalog)):
        indices = rng.choice(len(catalog), size=size, replace=False)
        states = [catalog[i] for i in indices]
        for cost in (0., .3):
            expected = [Edge(i, j, cost) for i, a in enumerate(states)
                        for j, b in enumerate(states)
                        if sum(x != y for x, y in zip(a, b)) == 1]
            assert block_moves(states, 1, unit_cost=cost) == expected


def test_single_block_moves_preserve_nonreflexive_label_semantics():
    nan = float('nan')
    states = [(nan, 0), (nan, 1)]
    expected = [Edge(i, j, 1.) for i, a in enumerate(states)
                for j, b in enumerate(states)
                if 0 < sum(x != y for x, y in zip(a, b)) <= 1]
    assert block_moves(states, 1) == expected


def test_shortest_plan_costs_agree_with_independent_floyd_warshall():
    rng=np.random.default_rng(60001)
    for _ in range(30):
        matrix=np.full((8,8),np.inf);np.fill_diagonal(matrix,0);edges=[]
        for i,j in product(range(8),repeat=2):
            if i!=j and rng.random()<.3:
                c=float(rng.integers(0,8));matrix[i,j]=c;edges.append(Edge(i,j,c))
        result=shortest_plans(8,edges,0)
        expected=shortest_path(matrix,directed=True,method='FW')[0]
        # scipy's dense graph treats zero off-diagonal as no edge: use sparse
        # explicit zero-edge representation for this parity check.
        from scipy.sparse import csr_matrix
        graph=csr_matrix(([e.cost for e in edges],([e.source for e in edges],[e.target for e in edges])),shape=(8,8))
        expected=shortest_path(graph,directed=True,method='FW')[0]
        np.testing.assert_allclose(result['costs'],expected)
        for target,path in enumerate(result['plans']):
            if path is not None:assert sum(matrix[a,b] for a,b in zip(path,path[1:]))==pytest.approx(result['costs'][target])


def test_zero_proxy_deterministic_full_information_exact_choice():
    r=certify(np.eye(3),[0,1,2],[0,2,3],np.zeros((3,3)),[0,0,2],design_fixed_before_outcomes=True,assumptions_established=True)
    assert r['proposed_index']==1 and r['selected_index']==0
    assert r['regret_upper_bound'] is None
    assert r['numerical_regret_upper_bound']==pytest.approx(0,abs=1e-10)


def test_bias_aware_radius_never_worse_and_direct_observation_removes_model_bias():
    from cora.reconfiguration.certificates import bias_aware_reconstruction
    f=BlockFeatures((2,2)).matrix(tuple(product(range(2),repeat=2)));e=np.arange(4);cov=np.eye(4)*.01
    base=reconstruction(f,e,cov);optimized=bias_aware_reconstruction(f,e,cov,structural_bound=10.)
    scale=np.sqrt(2*np.log(2*3/.05))
    original=scale*np.sqrt(base['variance_proxy'])+10*base['bias_amplification']
    new=scale*np.sqrt(optimized['variance_proxy'])+10*optimized['bias_amplification']
    assert np.all(new<=original+1e-9)
    assert max(optimized['bias_amplification'])<1e-6
    assert optimized['optimality_certified'] is False
    for target,a in enumerate(optimized['weights']):np.testing.assert_allclose(a@f,f[target]-f[0],atol=1e-7)


def test_bias_aware_retains_tiny_direct_improvement_and_reports_returned_radius():
    from cora.reconfiguration.certificates import bias_aware_reconstruction

    features = np.array([[1., 0.], [1., 1.], [1., 2.]])
    experiments = np.arange(3)
    covariance = np.eye(3) * 1e-24
    eta, delta = 4e-12, .05
    scale = np.sqrt(2 * np.log(2 * 2 / delta))
    minimum_variance = reconstruction(features, experiments, covariance)
    optimized = bias_aware_reconstruction(features, experiments, covariance,
                                           structural_bound=eta, delta=delta)

    def declared_radius(weights, target):
        residual = weights.copy()
        residual[target] -= 1.
        residual[0] += 1.
        return scale * np.sqrt(weights @ covariance @ weights) + eta * np.abs(residual).sum()

    direct = np.array([-1., 1., 0.])
    before = declared_radius(minimum_variance['weights'][1], 1)
    direct_radius = declared_radius(direct, 1)
    after = declared_radius(optimized['weights'][1], 1)
    assert 0 < before - direct_radius < 1e-10
    assert after <= direct_radius + 1e-24
    assert next(event for event in optimized['optimization'] if event['target'] == 1)['accepted_feasible_improvement']
    for event in optimized['optimization']:
        returned = declared_radius(optimized['weights'][event['target']], event['target'])
        assert event['radius_after'] == pytest.approx(returned, rel=1e-13, abs=1e-24)


def test_public_planner_returns_guarded_path_and_rejects_oracle_payload():
    from cora.reconfiguration.cli import plan
    import json
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    public=json.loads((root/'examples/reconfiguration/public_toy.json').read_text())
    result=plan(public)
    assert result['selected_plan_indices']==[0]
    assert result['proposed_plan_indices']==[0,1,3]
    assert result['plan_cost']==pytest.approx(0.)
    assert result['certificate']['regret_upper_bound'] is None
    assert result['certificate']['numerical_regret_upper_bound']==pytest.approx(0,abs=1e-8)
    assert not result['deployment_authorized']
    with pytest.raises(ValueError,match='private'):plan({**public,'true_values':[0,1,2,3]})
    with pytest.raises(ValueError,match='suspended'):plan({**public,'controller_paused_during_edits':False})


def test_public_cli_retains_status_quo_without_established_bounds():
    from cora.reconfiguration.cli import plan
    import json
    from pathlib import Path
    p=Path(__file__).resolve().parents[1]/'examples/reconfiguration/public_toy.json'
    public=json.loads(p.read_text());public['assumptions_established']=False
    result=plan(public)
    assert result['selected_plan_indices']==[0]
    assert result['proposed_plan_indices']==[0,1,3]
    assert not result['deployment_authorized']


def test_running_example_attains_two_indistinguishable_opposite_decisions():
    states=tuple(s for s in product(range(3),repeat=2) if s not in ((0,1),(1,0)))
    x=BlockFeatures((3,3)).matrix(states)
    e=[states.index(s) for s in ((0,0),(2,0),(0,2),(1,2),(1,1))]
    target=states.index((2,1));observed=states.index((2,0))
    means=np.array([0.,.4,.3,.2,.3]);eta=.15
    rec=reconstruction(x,e,np.zeros((5,5)))
    np.testing.assert_allclose(rec['weights'][target],[-2,1,1,-1,1],atol=1e-10)
    assert rec['bias_amplification'][target]==pytest.approx(6.)
    costs=shortest_plans(len(states),block_moves(states,1,unit_cost=.1),0)['costs']
    assert costs[target]==pytest.approx(.2)
    gains=[]
    for sign in (-1,1):
        residual=sign*eta*np.sign(rec['residual_weights'][target])
        theta=np.linalg.solve(x[e],means-residual[e]);truth=x@theta+residual
        np.testing.assert_allclose(truth[e],means,atol=1e-12)
        gains.append(truth[target]-truth[0]-costs[target])
        assert truth[observed]-truth[0]-costs[observed]==pytest.approx(.3)
    np.testing.assert_allclose(sorted(gains),[-.3,1.5],atol=1e-12)
    result=certify(x,e,means,np.zeros((5,5)),costs,structural_bound=eta,
                   design_fixed_before_outcomes=True,assumptions_established=True)
    assert result['proposed_index']==observed and result['selected_index']==0
    interval=next(v for v in result['intervals'] if v['target']==target)
    assert interval['lower']==pytest.approx(-.3)
    assert interval['upper']==pytest.approx(1.5)


def test_nearly_unidentifiable_target_cannot_authorize_deployment():
    from cora.reconfiguration.cli import plan
    features = np.array([[1., 0., 0.], [1., 1., 0.], [1., 1., 1e-10]])
    theta = np.array([.5, .4, -8e9])
    values = features @ theta
    np.testing.assert_allclose(values, [.5, .9, .1])
    result = certify(features, [0, 1], values[:2], np.zeros((2, 2)),
                     [0., .2, 0.], targets=[0, 2], structural_bound=0.,
                     design_fixed_before_outcomes=True, assumptions_established=True)
    assert result['intervals'][1]['lower'] > 0 and values[2] - values[0] < 0
    assert result['proposed_index'] == 2 and result['selected_index'] == 0
    assert not result['conditional_certificate'] and not result['adoption_authorized']
    assert result['regret_upper_bound'] is None
    public = {'states': [[0], [1], [2]], 'features': features.tolist(), 'initial': 0,
              'edges': [[0, 2, 0.]], 'experiments': [0, 1], 'means': values[:2].tolist(),
              'covariance_proxy': [[0., 0.], [0., 0.]], 'structural_bound': 0., 'delta': .05,
              'continuation_id': 'fixed', 'controller_paused_during_edits': True,
              'design_fixed_before_outcomes': True, 'assumptions_established': True}
    decision = plan(public)
    assert decision['proposed_plan_indices'] == [0, 2]
    assert decision['selected_plan_indices'] == [0]
    assert not decision['deployment_authorized']


def test_running_resource_constraints_force_a_deployment_detour():
    """The paper's endpoint contrast does not erase guarded path costs."""
    states = tuple(s for s in product(range(3), repeat=2)
                   if s not in ((0, 1), (1, 0)))
    result = shortest_plans(len(states), block_moves(states, 1, unit_cost=.1), 0)
    destination = states.index((1, 1))
    assert sum(a != b for a, b in zip(states[0], states[destination])) == 2
    assert result['costs'][destination] == pytest.approx(.3)
    path = [states[i] for i in result['plans'][destination]]
    assert len(path) == 4
    assert path[0] == (0, 0) and path[-1] == (1, 1)
    assert all(state not in ((0, 1), (1, 0)) for state in path)
    assert all(sum(a != b for a, b in zip(u, v)) == 1 for u, v in zip(path, path[1:]))
    # The observed 11 has value .3 above the baseline in the running example.
    # Treating Hamming distance as a plan cost would invent a net gain of .1.
    assert .3 - result['costs'][destination] == pytest.approx(0.)
    assert result['costs'][states.index((2, 1))] == pytest.approx(.2)

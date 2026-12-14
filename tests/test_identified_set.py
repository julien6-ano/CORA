"""Small exact checks for conditional LPs; no physical simulator is invoked."""
import itertools

import numpy as np
import pytest
from scipy.optimize import linprog

from cora.reconfiguration.identified_set import (
    bounded_return_proxy,
    finite_horizon_subgaussian_radius,
    identified_intervals,
)


def _catalogue(m=2, n=3):
    states = list(itertools.product(range(m), range(n)))
    x = np.array([[1.0] + [float(i == k) for k in range(1, m)]
                  + [float(j == k) for k in range(1, n)] for i, j in states])
    return states, x


def _row(result, target):
    return next(row for row in result["intervals"] if row["target"] == target)


def _independent_dual(x, e, y, rho, eta, target, baseline=0):
    """Independent affine-dual LP with explicit absolute-value epigraphs."""
    m, k = len(e), len(x)
    placement = np.eye(k)[:, e]
    b = np.eye(k)[target] - np.eye(k)[baseline]
    d = x[target] - x[baseline]
    matrix = np.block([
        [np.eye(m), -np.eye(m), np.zeros((m, k))],
        [-np.eye(m), -np.eye(m), np.zeros((m, k))],
        [placement, np.zeros((k, m)), -np.eye(k)],
        [-placement, np.zeros((k, m)), -np.eye(k)],
    ])
    rhs = np.r_[np.zeros(2 * m), b, -b]
    equality = np.hstack((x[e].T, np.zeros((x.shape[1], m + k))))
    bounds = [(None, None)] * m + [(0, None)] * (m + k)
    lo = linprog(np.r_[-y, rho, np.full(k, eta)], A_ub=matrix, b_ub=rhs,
                 A_eq=equality, b_eq=d, bounds=bounds, method="highs")
    hi = linprog(np.r_[y, rho, np.full(k, eta)], A_ub=matrix, b_ub=rhs,
                 A_eq=equality, b_eq=d, bounds=bounds, method="highs")
    assert lo.success and hi.success
    return -lo.fun, hi.fun


def test_conditional_set_tightens_a_global_affine_interval():
    states, x = _catalogue()
    # Saturating this observed cycle restricts the additive parameters.  A
    # fixed path still has kappa=4, but conditioning cuts the target half-width.
    e = np.array([states.index(s) for s in [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2)]])
    y = np.array([1.0, -1.0, -1.0, 1.0, 0.0])
    target = states.index((1, 2))
    result = identified_intervals(x, e, y, y, np.zeros(len(x)), structural_bound=1.0,
                                 assumptions_established=True)
    row = _row(result, target)
    assert result["status"] == "feasible"
    assert [row["lower"], row["upper"]] == pytest.approx([-3.0, 1.0])
    assert row["radius"] == pytest.approx(2.0)
    # Path 10--00--02 reconstructs the target; subtract observed 00 again.
    a = np.array([-2.0, 0.0, 1.0, 0.0, 1.0])
    assert a @ x[e] == pytest.approx(x[target] - x[0])
    affine_lower, affine_upper = a @ y - 4.0, a @ y + 4.0
    assert row["lower"] > affine_lower
    assert row["upper"] <= affine_upper
    assert row["radius"] < 4.0


def test_primal_matches_independent_box_dual():
    states, x = _catalogue(3, 3)
    e = np.array([0, 1, 2, 3, 4, 6, 8])
    theta = np.array([0.1, -0.2, 0.3, 0.7, -0.5])
    y = x[e] @ theta + np.array([0.03, -0.04, 0.0, 0.02, -0.03, 0.01, -0.01])
    rho = np.array([0.02, 0.04, 0.01, 0.03, 0.02, 0.01, 0.03])
    costs = np.arange(len(x)) * 0.01
    result = identified_intervals(x, e, y - rho, y + rho, costs, structural_bound=0.1,
                                 assumptions_established=True)
    assert result["status"] == "feasible"
    for target in range(1, len(states)):
        lower, upper = _independent_dual(x, e, y, rho, 0.1, target)
        row = _row(result, target)
        assert row["lower"] == pytest.approx(lower - costs[target], abs=1e-8)
        assert row["upper"] == pytest.approx(upper - costs[target], abs=1e-8)
        assert row["lower_diagnostics"]["numerical_checks_passed"]
        assert row["upper_diagnostics"]["primal_dual_gap"] < 1e-8


def test_nested_boxes_and_new_observations_only_shrink_intervals():
    _, x = _catalogue()
    theta = np.array([0.0, 0.3, -0.1, 0.5])
    e = np.array([0, 1, 2, 3, 4])
    y = x @ theta
    wide = identified_intervals(x, e, y[e] - 0.2, y[e] + 0.2, np.zeros(len(x)), structural_bound=0.1)
    narrow = identified_intervals(x, e, y[e] - 0.05, y[e] + 0.05, np.zeros(len(x)), structural_bound=0.1)
    added = identified_intervals(x, np.arange(len(x)), y - 0.05, y + 0.05,
                                 np.zeros(len(x)), structural_bound=0.1)
    for target in range(len(x)):
        a, b, c = (_row(r, target) for r in (wide, narrow, added))
        assert a["lower"] <= b["lower"] + 1e-8 <= c["lower"] + 2e-8
        assert a["upper"] >= b["upper"] - 1e-8 >= c["upper"] - 2e-8
    assert _row(added, 0)["lower"] == _row(added, 0)["upper"] == 0.0


def test_square_additive_data_do_not_create_an_artificial_improvement():
    states, x = _catalogue()
    e = np.array([0, 1, 2, 3])  # full-rank reference design
    theta = np.array([0.2, 0.4, -0.1, 0.6])
    y = x[e] @ theta
    result = identified_intervals(x, e, y, y, np.zeros(len(x)), structural_bound=0.2)
    for target in [states.index((1, 1)), states.index((1, 2))]:
        row = _row(result, target)
        assert row["radius"] == pytest.approx(4 * 0.2)
        assert row["center"] == pytest.approx((x[target] - x[0]) @ theta)


def test_unobserved_direction_stays_unbounded_without_public_support():
    x = np.array([[1.0, 0.0], [1.0, 1.0]])
    result = identified_intervals(x, [0], [0.0], [0.0], [0.0, 0.0], structural_bound=0.1,
                                 assumptions_established=True)
    assert result["status"] == "unsupported"
    assert result["unsupported_targets"] == [1]
    assert _row(result, 1)["lower"] is None
    assert _row(result, 1)["upper"] is None
    assert set(_row(result, 1)["unbounded_sides"]) == {"lower", "upper"}
    assert result["regret_upper_bound"] is None
    assert result["selected_index"] == 0


def test_public_support_bounds_unsupported_values_but_does_not_identify_coefficients():
    x = np.array([[1.0, 0.0], [1.0, 1.0]])
    result = identified_intervals(x, [0], [0.0], [0.0], [0.0, 0.0],
                                 return_bounds=(-2.0, 3.0), structural_bound=0.1)
    assert result["status"] == "feasible"
    assert [_row(result, 1)["lower"], _row(result, 1)["upper"]] == pytest.approx([-2.0, 3.0])


def test_incompatible_cycle_returns_inconsistent_not_widened_model():
    _, x = _catalogue(2, 2)
    y = [0.0, 0.0, 0.0, 1.0]
    result = identified_intervals(x, range(4), y, y, np.zeros(4), structural_bound=0.0,
                                 assumptions_established=True)
    assert result["status"] == "inconsistent_model"
    assert result["structural_bound"] == 0.0
    assert not result["adoption_authorized"]
    assert result["intervals"] == []


def test_assumptions_alone_allow_only_a_diagnostic_suggestion():
    x = np.array([[1.0, 0.0], [1.0, 1.0]])
    kwargs = dict(features=x, experiments=[0, 1], observation_lower=[0.0, 2.0],
                  observation_upper=[0.0, 2.0], costs=[0.0, 0.1])
    diagnostic = identified_intervals(**kwargs)
    assert diagnostic["suggested_index"] == 1
    assert diagnostic["selected_index"] == 0
    assert not diagnostic["adopted"] and not diagnostic["adoption_authorized"]
    established = identified_intervals(**kwargs, assumptions_established=True)
    assert established["suggested_index"] == 1
    assert established["selected_index"] == 0
    assert not established["adopted"] and not established["adoption_authorized"]
    assert not established["conditional_certificate"] and not established["intervals_certified"]
    assert not established["status_certified"] and not established["formal_arithmetic_verified"]
    assert established["regret_upper_bound"] is None
    assert established["diagnostic_regret_estimate"] == pytest.approx(1.9)


def test_ill_conditioned_bounded_catalogue_never_authorizes_false_gain():
    # HiGHS can round away the last feature and return a false positive lower
    # bound, despite true returns being bounded and exactly model-compatible.
    x = np.array([[1., 0., 0.], [1., 1., 0.], [1., 1., 1e-10]])
    theta = np.array([.5, .4, -8e9])
    truth = x @ theta
    assert np.all((0 <= truth) & (truth <= 1))
    np.testing.assert_allclose(truth[:2], [.5, .9])
    assert truth[2] - truth[0] == pytest.approx(-.4)
    result = identified_intervals(x, [0, 1], [.5, .9], [.5, .9], [0., 0., 0.],
                                  targets=[0, 2], structural_bound=0.,
                                  return_bounds=(0., 1.), assumptions_established=True)
    assert result['selected_index'] == 0
    assert not result['adoption_authorized'] and not result['adopted']
    assert not result['conditional_certificate'] and not result['intervals_certified']
    assert result['regret_upper_bound'] is None
    # Preserve the numerical suggestion as a diagnostic even if a future
    # solver fixes the specific incorrect projection exposed by this example.
    target_rows = [row for row in result['intervals'] if row['target'] == 2]
    if target_rows and target_rows[0]['lower'] is not None and target_rows[0]['lower'] > 0:
        assert result['suggested_index'] == 2
        assert target_rows[0]['lower'] > truth[2] - truth[0]


def test_empty_observations_preserve_zero_baseline_and_unbounded_other_target():
    result = identified_intervals([[1.0, 0.0], [1.0, 1.0]], [], [], [], [0.0, 0.0])
    assert result["status"] == "unsupported"
    assert _row(result, 0)["lower"] == _row(result, 0)["upper"] == 0.0


def test_values_identify_without_identifying_duplicate_coefficients():
    x = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, 2.0, 2.0]])
    result = identified_intervals(x, [0, 1], [0.0, 2.0], [0.0, 2.0], [0.0, 0.0, 0.0])
    assert result["status"] == "feasible"
    assert [_row(result, 2)["lower"], _row(result, 2)["upper"]] == pytest.approx([4.0, 4.0])
    assert np.linalg.matrix_rank(x[[0, 1]]) < x.shape[1]


def test_numerical_failure_is_not_relabelled_as_inconsistency(monkeypatch):
    from types import SimpleNamespace
    import cora.reconfiguration.identified_set as module

    monkeypatch.setattr(module, "linprog", lambda *args, **kwargs: SimpleNamespace(
        status=4, success=False, message="Numerical difficulty", nit=0))
    result = identified_intervals([[1.0], [1.0]], [0], [0.0], [0.0], [0.0, 0.0])
    assert result["status"] == "numerical_failure"
    assert not result["adoption_authorized"]
    assert result["intervals"] == []


def test_finite_horizon_radius_matches_explicit_union_bound_and_support_proxy():
    n = np.array([0, 1, 4, 16])
    radii = finite_horizon_subgaussian_radius(n, 0.5, 6, 32, 0.05)
    assert np.isinf(radii[0])
    assert radii[1:] == pytest.approx(0.5 * np.sqrt(2 * np.log(2 * 6 * 32 / 0.05) / n[1:]))
    assert np.all(np.diff(radii[1:]) < 0)
    assert bounded_return_proxy(-2, 6) == 4
    assert finite_horizon_subgaussian_radius([1, 2], 0, 2, 4).tolist() == [0.0, 0.0]


@pytest.mark.parametrize("counts,proxy,k,b,delta", [
    ([-1], 1, 2, 4, 0.05), ([1.5], 1, 2, 4, 0.05), ([5], 1, 2, 4, 0.05),
    ([1], -1, 2, 4, 0.05), ([1], 1, 0, 4, 0.05), ([1], 1, 2, 0, 0.05),
    ([1], 1, 2, 4, 1.0), ([np.nan], 1, 2, 4, 0.05),
])
def test_radius_rejects_unjustified_inputs(counts, proxy, k, b, delta):
    with pytest.raises(ValueError):
        finite_horizon_subgaussian_radius(counts, proxy, k, b, delta)


def test_rejects_fractional_indices_and_invalid_costs():
    x = [[1.0, 0.0], [1.0, 1.0]]
    with pytest.raises(ValueError):
        identified_intervals(x, [0.1], [0.0], [0.0], [0.0, 0.0])
    with pytest.raises(ValueError):
        identified_intervals(x, [0], [0.0], [0.0], [0.1, 0.0])
    with pytest.raises(ValueError):
        bounded_return_proxy(1, -1)


def test_analytic_point_contrasts_match_lp_and_skip_only_observed_objectives(monkeypatch):
    import cora.reconfiguration.identified_set as module

    _, x = _catalogue(2, 3)
    e = np.array([0, 1, 2, 3])
    y = (x @ np.array([.5, .2, -.1, .3]))[e]
    costs = np.arange(len(x)) * .01
    kwargs = dict(features=x, experiments=e, observation_lower=y, observation_upper=y,
                  costs=costs, structural_bound=.05)
    original = module.linprog
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, 'linprog', counted)
    full = identified_intervals(**kwargs)
    full_calls = len(calls)
    calls.clear()
    fast = identified_intervals(**kwargs, analytic_observed=True)
    assert full['status'] == fast['status'] == 'feasible'
    assert full['suggested_index'] == fast['suggested_index']
    assert fast['observed_point_shortcuts'] == 3
    assert len(calls) == full_calls - 2 * fast['observed_point_shortcuts']
    for ordinary, shortcut in zip(full['intervals'], fast['intervals']):
        assert ordinary['status'] == shortcut['status']
        assert shortcut['lower'] == pytest.approx(ordinary['lower'], abs=1e-8)
        assert shortcut['upper'] == pytest.approx(ordinary['upper'], abs=1e-8)
    assert _row(fast, 1)['lower_diagnostics']['method'] == 'direct_point_observations'
    assert not fast['adoption_authorized'] and not fast['intervals_certified']
    assert 'observed_point_shortcuts' not in full


def test_analytic_point_contrasts_require_exact_boxes_and_feasibility():
    _, x = _catalogue(2, 2)
    y = np.array([0., .2, .3, .5])
    high = y.copy()
    high[1] += .01
    result = identified_intervals(x, range(4), y, high, np.zeros(4), structural_bound=.1,
                                  analytic_observed=True)
    assert result['observed_point_shortcuts'] == 2
    assert _row(result, 1)['lower_diagnostics']['solver_status'] is not None
    assert _row(result, 2)['lower_diagnostics']['method'] == 'direct_point_observations'

    # An inconsistent compatible set is rejected before any shortcut.
    impossible = identified_intervals(x, range(4), [0., 0., 0., 1.], [0., 0., 0., 1.],
                                      np.zeros(4), analytic_observed=True)
    assert impossible['status'] == 'inconsistent_model'
    assert impossible['intervals'] == []
    with pytest.raises(ValueError, match='analytic_observed'):
        identified_intervals(x, [0], [0.], [0.], np.zeros(4), analytic_observed='yes')


def test_analytic_shortcut_handles_mixed_boxes_and_public_support():
    # Compare against the original LP on several feasible nonadditive models,
    # with some point boxes, a noisy box and finite catalogue-wide support.
    _, x = _catalogue(2, 3)
    rng = np.random.default_rng(4113)
    e = np.array([0, 1, 2, 3])
    for _ in range(5):
        truth = x @ rng.uniform(-.2, .2, size=x.shape[1]) + rng.uniform(-.025, .025, size=len(x))
        low, high = truth[e].copy(), truth[e].copy()
        low[2] -= .02
        high[2] += .02
        costs = np.arange(len(x)) * .01
        kwargs = dict(features=x, experiments=e, observation_lower=low, observation_upper=high,
                      costs=costs, structural_bound=.05, return_bounds=(-2., 2.))
        full = identified_intervals(**kwargs)
        fast = identified_intervals(**kwargs, analytic_observed=True)
        assert full['status'] == fast['status'] == 'feasible'
        assert full['suggested_index'] == fast['suggested_index']
        assert fast['observed_point_shortcuts'] == 2
        for before, after in zip(full['intervals'], fast['intervals']):
            assert before['status'] == after['status']
            assert before['lower'] == pytest.approx(after['lower'], abs=1e-8)
            assert before['upper'] == pytest.approx(after['upper'], abs=1e-8)

    # A non-point baseline prevents shortcuts, even when targets are exact.
    low, high = truth[e].copy(), truth[e].copy()
    high[0] += 1e-12
    result = identified_intervals(x, e, low, high, np.zeros(len(x)), structural_bound=.05,
                                  return_bounds=(-2., 2.), analytic_observed=True)
    assert result['observed_point_shortcuts'] == 0


def test_analytic_shortcut_falls_back_when_status_quo_is_not_observed():
    x = np.array([[1., 0.], [1., 1.]])
    kwargs = dict(features=x, experiments=[1], observation_lower=[.7], observation_upper=[.7],
                  costs=[0., .1], structural_bound=.05, return_bounds=(0., 1.))
    full = identified_intervals(**kwargs)
    fast = identified_intervals(**kwargs, analytic_observed=True)
    assert fast['observed_point_shortcuts'] == 0
    assert fast['status'] == full['status']
    assert fast['suggested_index'] == full['suggested_index']
    assert _row(fast, 1)['lower'] == pytest.approx(_row(full, 1)['lower'], abs=1e-8)
    assert _row(fast, 1)['upper'] == pytest.approx(_row(full, 1)['upper'], abs=1e-8)


@pytest.mark.parametrize('measured,expected', [(0.9e-8, 0), (1.1e-8, 1)])
def test_analytic_point_decisions_near_tolerance_remain_diagnostic(measured, expected):
    # Ties use the declared tolerance; neither direct float arithmetic nor a
    # solver result is a formal certificate near this threshold.
    x = [[1., 0.], [1., 1.]]
    result = identified_intervals(x, [0, 1], [0., measured], [0., measured], [0., 0.],
                                  analytic_observed=True, tolerance=1e-8)
    assert result['status'] == 'feasible'
    assert result['suggested_index'] == expected
    assert _row(result, 1)['lower'] == measured
    assert result['selected_index'] == 0 and not result['adoption_authorized']
    assert not result['formal_arithmetic_verified']

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cora.reconfiguration.brasier_charging import CapacityLimitedCharging, make_limited_evaluator
from cora.reconfiguration.physical import NativeAdapter


@pytest.fixture(scope='module')
def adapter():
    profile = {'domain': 'brasier', 'context': 'forecast_day', 'controller': 'scripted_fixed'}
    config = {'gamma': 1., 'horizon': {'brasier': 120}, 'edit_cost': .25, 'chunk_steps': 120}
    return NativeAdapter(profile, config, 835042)


def test_native_weighted_moves_match_pairwise_definition(adapter):
    from cora.reconfiguration.paths import Edge
    expected = [Edge(i, j, adapter.config['edit_cost'] * float(np.count_nonzero(
        adapter.assignments[i] != adapter.assignments[j])))
        for i, a in enumerate(adapter.states) for j, b in enumerate(adapter.states)
        if sum(x != y for x, y in zip(a, b)) == 1]
    assert adapter.edges == expected


def sample_state_and_actions(adapter, energy=(10., 10., 10., 10.), alive=(True, True, True, True)):
    env = adapter.env
    _, state = env.reset(jax.random.PRNGKey(42))
    state = state.replace(drone_pos=jnp.tile(state.base, (4, 1)),
                          drone_energy=jnp.asarray(energy),
                          drone_alive=jnp.asarray(alive))
    return state, {name: jnp.array(0) for name in env.agents}


def assert_same_tree(a, b):
    assert jax.tree_util.tree_structure(a) == jax.tree_util.tree_structure(b)
    for left, right in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))


def test_full_capacity_is_exact_native_transition(adapter):
    state, actions = sample_state_and_actions(adapter)
    limited = CapacityLimitedCharging(adapter.env, 4)
    key = jax.random.PRNGKey(123)
    assert_same_tree(adapter.env.step_env(key, state, actions), limited.step_env(key, state, actions))
    np.testing.assert_array_equal(np.asarray(limited.allocation(state, actions)[1]), [True] * 4)
    assert len(adapter.states) == 36
    assert limited.provenance()['slots'] == 4


def test_single_slot_applies_before_crashes_and_rewards(adapter):
    state, actions = sample_state_and_actions(adapter, energy=(10., .2, 10., 10.))
    limited = CapacityLimitedCharging(adapter.env, 1)
    eligible, served, denied = limited.allocation(state, actions)
    np.testing.assert_array_equal(eligible, [True] * 4)
    np.testing.assert_array_equal(served, [True, False, False, False])
    np.testing.assert_array_equal(denied, [False, True, True, True])
    key = jax.random.PRNGKey(12)
    _, new, rewards, _, _ = jax.jit(limited.step_env)(key, state, actions)
    _, old, original_rewards, _, _ = adapter.env.step_env(key, state, actions)
    expected = np.array([10. - adapter.env.config.drone_hover_cost + adapter.env.config.drone_recharge,
                         0., 10. - adapter.env.config.drone_hover_cost,
                         10. - adapter.env.config.drone_hover_cost])
    np.testing.assert_allclose(new.drone_energy, expected, atol=1e-5)
    np.testing.assert_array_equal(new.drone_alive, [True, False, True, True])
    assert float(new.stats[3] - old.stats[3]) == 1
    assert float(rewards[adapter.env.agents[0]] - original_rewards[adapter.env.agents[0]]) == -adapter.env.config.crash_penalty


def test_dead_and_nonstation_drones_never_consume_slots(adapter):
    state, actions = sample_state_and_actions(adapter, alive=(False, True, True, True))
    pos = np.asarray(state.drone_pos).copy()
    pos[1] = (0, 0) if tuple(np.asarray(state.base)) != (0, 0) else (0, 1)
    state = state.replace(drone_pos=jnp.asarray(pos))
    limited = CapacityLimitedCharging(adapter.env, 1)
    eligible, served, denied = limited.allocation(state, actions)
    np.testing.assert_array_equal(eligible, [False, False, True, True])
    np.testing.assert_array_equal(served, [False, False, True, False])
    np.testing.assert_array_equal(denied, [False, False, False, True])


def test_single_eligible_drone_equals_native(adapter):
    state, actions = sample_state_and_actions(adapter)
    pos = np.asarray(state.drone_pos).copy()
    away = (0, 0) if tuple(np.asarray(state.base)) != (0, 0) else (0, 1)
    pos[1:] = away
    state = state.replace(drone_pos=jnp.asarray(pos))
    limited = CapacityLimitedCharging(adapter.env, 1)
    assert not np.any(limited.allocation(state, actions)[2])
    key = jax.random.PRNGKey(94)
    assert_same_tree(adapter.env.step_env(key, state, actions), limited.step_env(key, state, actions))


def test_reject_invalid_capacity_and_native_source_change(adapter, monkeypatch):
    for value in (0, 5, True, 1.5):
        with pytest.raises(ValueError):
            CapacityLimitedCharging(adapter.env, value)
    import cora.reconfiguration.brasier_charging as charging
    monkeypatch.setattr(charging, 'SUPPORTED_NATIVE_ENV_SHA256', 'not-the-source-digest')
    with pytest.raises(RuntimeError, match='source digest'):
        CapacityLimitedCharging(adapter.env, 1)


def test_real_evaluator_runs_one_bounded_rollout(adapter):
    evaluator, env = make_limited_evaluator(adapter, 1, steps=1)
    assert callable(evaluator) and env.slots == 1
    out = evaluator(adapter.assignments[:1], jax.random.split(jax.random.PRNGKey(5), 1), chunk=1, key_chunk=1)
    assert out['return'].shape == (1, 1)
    assert np.isfinite(out['return']).all()


def test_instrumented_rollout_matches_native_evaluator(adapter):
    from brasier.policies import ScriptedTeam
    from run_brasier_charging_micro import instrumented_rollouts

    evaluator, env = make_limited_evaluator(adapter, 1, steps=1)
    key = 123456
    # make_evaluator receives the actual key, while the instrumentation accepts
    # a raw seed; supply the PRNGKey for that same raw seed to the reference.
    expected = evaluator(adapter.assignments[:1], jnp.stack([jax.random.PRNGKey(key)]), chunk=1, key_chunk=1)
    ret, counts, energy, crashes = instrumented_rollouts(env, ScriptedTeam(env), adapter.assignments[:1], [key], 1)
    np.testing.assert_array_equal(ret, expected['return'])
    assert counts.shape == (1, 1, 4) and counts[0, 0, 0] == counts[0, 0, 1] + counts[0, 0, 2]
    assert energy.shape == (1, 1, 4) and crashes.shape == (1, 1)

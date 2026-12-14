"""Minimal stand-ins for the JaxMARL base class and spaces when JaxMARL is absent.

Semantics follow jaxmarl.environments.multi_agent_env.MultiAgentEnv: ``step``
calls ``step_env`` and auto-resets when ``dones['__all__']`` is true.
"""
from functools import partial

import jax
import jax.numpy as jnp


class Discrete:
    def __init__(self, num_categories, dtype=jnp.int32):
        self.n, self.shape, self.dtype = num_categories, (), dtype

    def sample(self, key):
        return jax.random.randint(key, (), 0, self.n, self.dtype)


class Box:
    def __init__(self, low, high, shape, dtype=jnp.float32):
        self.low, self.high, self.shape, self.dtype = low, high, shape, dtype

    def sample(self, key):
        return jax.random.uniform(key, self.shape, self.dtype, self.low, self.high)


class MultiAgentEnv:
    def __init__(self, num_agents):
        self.num_agents = num_agents
        self.agents = [f"agent_{i}" for i in range(num_agents)]
        self.observation_spaces, self.action_spaces = {}, {}

    @partial(jax.jit, static_argnums=(0,))
    def step(self, key, state, actions, reset_state=None):
        key, key_reset = jax.random.split(key)
        obs_st, states_st, rewards, dones, infos = self.step_env(key, state, actions)
        if reset_state is None:
            obs_re, states_re = self.reset(key_reset)
        else:
            states_re, obs_re = reset_state, self.get_obs(reset_state)
        pick = lambda x, y: jax.lax.select(dones["__all__"], x, y)
        return jax.tree.map(pick, obs_re, obs_st), jax.tree.map(pick, states_re, states_st), rewards, dones, infos

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    @property
    def name(self):
        return type(self).__name__

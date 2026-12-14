"""Chunked lossless episodes. Chunk records survive interruption; no pickle."""
from functools import partial
import os
from pathlib import Path
import uuid
import jax
import jax.numpy as jnp
import numpy as np
from cora.server.storage import atomic_json, digest, read_json, seal, verify_unit


@partial(jax.jit, static_argnums=(0, 1, 3))
def rollout_block(env, policy, carry, steps):
    def step(carry, _):
        state, key, hidden, dones, alive = carry
        key, action_key, step_key = jax.random.split(key, 3)
        obs = env.get_obs(state)
        actions, new_hidden = policy.act(obs, hidden, dones, action_key)
        _, next_state, rewards, done, info = getattr(env, 'evaluation_step', env.step)(step_key, state, actions)
        next_state = jax.tree.map(lambda new, old: jnp.where(alive, new, old), next_state, state)
        mean = jnp.mean(jnp.stack([rewards[a] for a in env.agents])) * alive
        record = {'state': state, 'observations': obs, 'actions': actions,
                  'rewards': rewards, 'mean_reward': mean, 'dones': done, 'info': info,
                  'hidden_before': hidden, 'hidden_after': new_hidden,
                  'action_key': action_key, 'transition_key': step_key, 'alive': alive}
        return (next_state, key, new_hidden, jnp.stack([done[a] for a in env.agents]), alive & ~done['__all__']), record
    return jax.lax.scan(step, carry, None, steps)


def flatten(tree):
    return {jax.tree_util.keystr(path): np.asarray(value)
            for path, value in jax.tree_util.tree_flatten_with_path(tree)[0]}


def save_arrays(path, arrays):
    path = Path(path)
    if any(np.asarray(value).dtype.hasobject for value in arrays.values()):
        raise TypeError('Object arrays/pickle are forbidden')
    temporary = path.with_name(path.name + '.writing-' + uuid.uuid4().hex)
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def record_episode(folder, env, policy, state, key, horizon, gamma, metadata, chunk_steps=32):
    folder = Path(folder)
    if (folder / 'COMPLETED.json').exists():
        return verify_unit(folder)
    if folder.exists() and any(folder.iterdir()):
        raise ValueError('Use a fresh episode ID for an unsealed episode')
    if horizon < 1 or not 0 < gamma <= 1 or chunk_steps < 1:
        raise ValueError('Invalid rollout configuration')
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(folder / 'episode.json', {'horizon': horizon, 'gamma': gamma,
                'chunk_steps': chunk_steps, 'metadata': metadata,
                'initial_prng_key':np.asarray(key).tolist(), 'agent_names':list(env.agents),
                'dt':float(env._env.dt), 'agent_radius':float(getattr(env._env,'rad',.3)),
                'semantics': 'pre-transition full state/observation/action and post-action reward/done/info; final state separately; alive masks match fixed-continuation simulation'})
    save_arrays(folder / 'initial.npz', flatten(state))
    carry = (state, key, policy.initial_hidden(), jnp.zeros(env.num_agents, bool), jnp.array(True))
    total = 0.
    achieved = np.asarray(state.env_state.goal_reached, bool).copy()
    collisions = np.asarray(state.env_state.move_term, bool).copy()
    first = np.where(achieved, 0, horizon).astype(float)
    schema = {}
    static = {}
    chunks = []
    tree_structure = None
    # Detect temporally constant leaves per chunk. Store constants once by content
    # hash, so maps and mission metadata are not duplicated across every step.
    for start in range(0, horizon, chunk_steps):
        steps = min(chunk_steps, horizon - start)
        carry, trace = rollout_block(env, policy, carry, steps)
        arrays = flatten(trace)
        tree_structure = str(jax.tree_util.tree_structure(trace))
        dynamic, constants, new_constants = {}, {}, {}
        for name, array in arrays.items():
            if array.dtype.hasobject:
                raise TypeError('Object arrays are forbidden')
            if array.shape[0] != steps:
                raise ValueError('Missing time dimension in recorded leaf')
            schema[name] = {'dtype': str(array.dtype), 'shape_per_step': list(array.shape[1:])}
            if np.all(array == array[0]):
                value = array[0]
                token = __import__('hashlib').sha256(value.dtype.str.encode() + repr(value.shape).encode() + value.tobytes()).hexdigest()
                if token not in static:
                    static[token] = f'constants_{start:06d}.npz'
                    new_constants[token] = value
                constants[name] = {'file': static[token], 'key': token}
            else:
                dynamic[name] = array
        if new_constants:
            save_arrays(folder / f'constants_{start:06d}.npz', new_constants)
        filename = f'chunk_{start:06d}.npz'
        save_arrays(folder / filename, dynamic)
        rewards = np.asarray(trace['mean_reward'])
        total += float(rewards @ (gamma ** np.arange(start, start + steps)))
        flags = np.asarray(trace['state'].env_state.goal_reached, bool)
        touched = np.asarray(trace['state'].env_state.move_term, bool)
        new = ~achieved & flags.any(0)
        first[new] = start + np.argmax(flags[:, new], axis=0)
        achieved |= flags.any(0)
        collisions |= touched.any(0)
        chunks.append({'file': filename, 'start': start, 'steps': steps,
                       'sha256': digest(folder / filename), 'constants': constants})
        atomic_json(folder / 'chunks.json', {'schema': schema, 'tree_structure':tree_structure, 'chunks': chunks,
                    'recorded_steps': start + steps, 'complete': False})
    final = carry[0]
    new = ~achieved & np.asarray(final.env_state.goal_reached, bool)
    first[new] = horizon
    achieved |= np.asarray(final.env_state.goal_reached, bool)
    collisions |= np.asarray(final.env_state.move_term, bool)
    save_arrays(folder / 'final.npz', flatten(final))
    atomic_json(folder / 'chunks.json', {'schema': schema, 'tree_structure':tree_structure, 'chunks': chunks,
                'recorded_steps': horizon, 'complete': True})
    summary = {'return': total, 'goals_reached': int(achieved.sum()),
               'collisions': int(collisions.sum()), 'steps': horizon,
               'mean_goal_time_censored': float(first.mean() * env._env.dt),
               'metadata': metadata}
    seal(folder, summary)
    return summary


def iter_chunks(folder):
    """Load bounded blocks of host arrays; does not import or instantiate physics."""
    folder = Path(folder)
    index = read_json(folder / 'chunks.json')
    for chunk in index['chunks']:
        with np.load(folder / chunk['file'], allow_pickle=False) as archive:
            arrays = {name: archive[name].copy() for name in archive.files}
        for name, reference in chunk['constants'].items():
            with np.load(folder / reference['file'], allow_pickle=False) as archive:
                value = archive[reference['key']]
                arrays[name] = np.broadcast_to(value, (chunk['steps'],) + value.shape)
        yield chunk['start'], arrays


def array_from_episode(folder, key):
    return np.concatenate([arrays[key] for _, arrays in iter_chunks(folder)], axis=0)

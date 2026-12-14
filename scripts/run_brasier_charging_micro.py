#!/usr/bin/env python3
"""Frozen tiny development smoke-pilot for shared BRASIER charging.

No CORA decision or confirmatory inference: two fixed catalogue organizations,
two observation keys and two disjoint reference keys per scene and capacity.
Run prepare before starting the snapshot's run command; never overwrite.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import tarfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONTEXTS = ('forecast_day', 'open_season')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')


def ints(item):
    if type(item) is int:
        yield item
    elif isinstance(item, dict):
        for value in item.values():
            yield from ints(value)
    elif isinstance(item, list):
        for value in item:
            yield from ints(value)


def prepare(folder):
    from cora.reconfiguration.prospective_brasier import partition_seeds
    folder.mkdir(parents=True, exist_ok=False)
    forbidden = set()
    for path in (ROOT / 'configs').glob('**/*.json'):
        forbidden.update(ints(json.loads(path.read_text())))
    for path in (ROOT / 'outputs').glob('**/scene.json'):
        try:
            forbidden.add(json.loads(path.read_text())['scene_seed'])
        except (ValueError, KeyError):
            continue
    seeds = []
    while len(seeds) < len(CONTEXTS):
        seed = secrets.randbelow(2**31 - 1) + 1
        if seed not in forbidden:
            forbidden.add(seed); seeds.append(seed)
    protocol = {'status': 'pre-outcome fixed development smoke-pilot; never final analysis',
                'contexts_and_seeds': dict(zip(CONTEXTS, seeds)),
                'episodes': {c: partition_seeds(s, c, {'calibration': 1, 'observations': 2, 'reference': 2})
                             for c, s in zip(CONTEXTS, seeds)},
                'banks_used': ['observations', 'reference'], 'organizations': [0, 35], 'catalogue_size': 36,
                'capacities': [4, 1], 'priority': 'lowest drone ID first', 'horizon': 120,
                'seed_rule': 'generated before outcomes, absent from known config integers and archived scene identifiers',
                'pairing': 'same scene, organization and bank episode keys across capacities; observation and reference keys disjoint',
                'metrics': ['raw_return', 'eligible_requests', 'served_requests', 'denied_requests', 'active_steps',
                            'end_drone_energy', 'crashes'],
                'limitations': 'two scenes and two organizations; descriptive development only; no inference on CORA claims'}
    write(folder / 'protocol.json', protocol)
    archive = folder / 'snapshot.tar.gz'
    items = ['src/cora', 'third_party/brasier', 'third_party/JaxMARL/jaxmarl',
             'scripts/run_brasier_charging_micro.py', 'pyproject.toml', 'requirements-lock.txt']
    def keep(info):
        return None if any(x in ('.git', '__pycache__', '.pytest_cache') for x in Path(info.name).parts) or info.name.endswith('.pyc') else info
    with tarfile.open(archive, 'w:gz') as tar:
        for item in items:
            tar.add(ROOT / item, arcname=item, filter=keep)
    with tarfile.open(archive, 'r:gz') as tar:
        contents = {x.name: hashlib.sha256(tar.extractfile(x).read()).hexdigest() for x in tar.getmembers() if x.isfile()}
    write(folder / 'seal.json', {'protocol_sha256': sha(folder / 'protocol.json'),
                                 'snapshot_sha256': sha(archive), 'file_sha256': contents})
    snapshot = folder / 'snapshot'
    snapshot.mkdir()
    with tarfile.open(archive, 'r:gz') as tar:
        tar.extractall(snapshot, filter='data')
    print(json.dumps({'snapshot_sha256': sha(archive), 'contexts_and_seeds': protocol['contexts_and_seeds']}), flush=True)


def instrumented_rollouts(env, policy, assignments, raw_keys, steps):
    import jax
    import jax.numpy as jnp

    def episode(assignment, key):
        reset_key, continuation_key = jax.random.split(key)
        _, state = env.reset(reset_key)
        _, state = env.reassign(state, assignment[:env.config.n_drones], assignment[env.config.n_drones:])
        carry = policy.init(state)
        _, loop_key = jax.random.split(continuation_key)  # Matches rollout_final.

        def body(acc, k):
            st, pc, total, counts = acc
            action_key, step_key = jax.random.split(k)
            actions, next_pc = policy(action_key, st, pc)
            eligible, served, denied = env.allocation(st, actions)
            _, new, rewards, _, _ = env.step_env(step_key, st, actions)
            active = ~st.done
            counts = counts + jnp.where(active, jnp.array([eligible.sum(), served.sum(), denied.sum(), 1]), jnp.zeros(4, jnp.int32))
            total = total + jnp.where(active, rewards[env.agents[0]], 0.)
            new = jax.tree.map(lambda a, b: jnp.where(st.done, a, b), st, new)
            return (new, next_pc, total, counts), None

        init = (state, carry, jnp.zeros(()), jnp.zeros(4, dtype=jnp.int32))
        (last, _, total, counts), _ = jax.lax.scan(body, init, jax.random.split(loop_key, steps))
        return total, counts, last.drone_energy, last.stats[3]

    keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(raw_keys, dtype=jnp.uint32))
    function = jax.jit(jax.vmap(jax.vmap(episode, (None, 0)), (0, None)))
    return jax.tree.map(np.asarray, function(jnp.asarray(assignments), keys))


def run(folder):
    import jax
    import scipy
    from brasier.policies import ScriptedTeam
    from cora.reconfiguration.brasier_charging import CapacityLimitedCharging
    from cora.reconfiguration.physical import NativeAdapter

    seal = json.loads((folder / 'seal.json').read_text())
    if sha(folder / 'protocol.json') != seal['protocol_sha256'] or sha(folder / 'snapshot.tar.gz') != seal['snapshot_sha256']:
        raise ValueError('Frozen protocol or snapshot changed')
    for path, digest in seal['file_sha256'].items():
        if sha(ROOT / path) != digest:
            raise ValueError('Extracted snapshot source differs: ' + path)
    protocol = json.loads((folder / 'protocol.json').read_text())
    out = folder / 'results'
    out.mkdir(exist_ok=False)
    write(out / 'runtime.json', {'jax': jax.__version__, 'numpy': np.__version__, 'scipy': scipy.__version__,
                                 'python': os.sys.version, 'started_unix': time.time(),
                                 'seal_sha256': sha(folder / 'seal.json')})
    for context, seed in protocol['contexts_and_seeds'].items():
        profile = {'domain': 'brasier', 'context': context, 'controller': 'scripted_fixed'}
        config = {'gamma': 1., 'horizon': {'brasier': protocol['horizon']}, 'edit_cost': .25, 'chunk_steps': 120}
        adapter = NativeAdapter(profile, config, seed)
        if len(adapter.states) != protocol['catalogue_size']:
            raise ValueError('Catalogue differs from frozen expectation')
        orgs = protocol['organizations']
        for slots in protocol['capacities']:
            env = CapacityLimitedCharging(adapter.env, slots)
            policy = ScriptedTeam(env)
            for bank in protocol['banks_used']:
                keys = protocol['episodes'][context][bank]
                t0 = time.monotonic()
                ret, counts, energy, crashes = instrumented_rollouts(env, policy, adapter.assignments[orgs], keys, protocol['horizon'])
                records = []
                for i, org in enumerate(orgs):
                    for j, key in enumerate(keys):
                        req, served, denied, active = map(int, counts[i, j])
                        if req != served + denied or not 0 <= denied <= req or not np.isfinite(ret[i, j]):
                            raise ValueError('Invalid instrumented result')
                        records.append({'organization': org, 'episode_key': int(key), 'return': float(ret[i, j]),
                                        'eligible_requests': req, 'served_requests': served, 'denied_requests': denied,
                                        'active_steps': active, 'end_drone_energy': energy[i, j].tolist(),
                                        'crashes': int(crashes[i, j])})
                write(out / f'{context}-slots{slots}-{bank}.json',
                      {'context': context, 'seed': seed, 'slots': slots, 'bank': bank, 'records': records,
                       'catalogue_sha256': hashlib.sha256(np.asarray(adapter.assignments).tobytes()).hexdigest(),
                       'states': [list(map(int, s)) for s in adapter.states], 'adapter_provenance': env.provenance(),
                       'return_support_raw': [adapter.low, adapter.high], 'wall_seconds': time.monotonic() - t0})
                print(f'Completed {context} slots={slots} bank={bank}', flush=True)
    write(out / 'complete.json', {'status': 'complete', 'finished_unix': time.time(),
                                   'result_sha256': {p.name: sha(p) for p in out.glob('*.json')}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run'))
    parser.add_argument('--folder', required=True, type=Path)
    args = parser.parse_args()
    (prepare if args.action == 'prepare' else run)(args.folder.resolve())

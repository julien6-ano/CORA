"""Record fresh native JaxNav values and complete numerical episode traces.

One process generates a bounded batch at a time. Historical generators and
campaigns are unchanged. Outputs are evaluation data, never selector inputs.
Only sealed chunks/scenes are reused; source or configuration changes require
a new output directory. No training and no added measurement noise occur here.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import partial
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import time
import uuid

import numpy as np

from cora.server.storage import atomic_json, digest, identity, lock, now

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "cora-conditioned-native-v1"
STATIC_FIELDS = {"map_data", "goal"}


def return_bounds(horizon, gamma):
    if horizon < 2 or not 0 < gamma <= 1:
        raise ValueError("Horizon >=2 and discount in (0,1] required")
    discounted_steps = horizon if gamma == 1 else (1 - gamma ** horizon) / (1 - gamma)
    return {
        "lower": -4.0 - .01 * discounted_steps, "upper": 4.0,
        "conditions": ["native goal_rew=4, coll_rew=-4, dt_rew=-0.01",
                       "rew_lambda=0 and share_only_sparse=True",
                       "evaporating=True; a goal/collision event occurs at most once per agent",
                       "team mean of sparse rewards; no reward noise added"],
        "derivation": "Per agent: at most one -4 collision or +4 goal event; time penalty is at least -0.01 per discounted step. Team averaging preserves the interval.",
        "source": "third_party/JaxMARL/jaxmarl/environments/jaxnav/jaxnav_env.py:compute_reward",
        "rollout_noise_proxy": 0.0,
        "rollout_noise_basis": "fixed reset, deterministic native transitions and fixed controller without exploration",
        "structural_bound_established_by_calibration": False,
    }


def numeric_npz(path, arrays):
    """Atomically publish only numeric, pickle-free compressed arrays."""
    path = Path(path)
    checked = {}
    for key, value in arrays.items():
        array = np.asarray(value)
        if array.dtype.kind not in "biufc":
            raise ValueError("Non-numerical trace array: " + key)
        if array.dtype.kind in "fc" and not np.isfinite(array).all():
            raise ValueError("Nonfinite trace array: " + key)
        checked[key] = array
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing-" + uuid.uuid4().hex)
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **checked)
        stream.flush()
        os.fsync(stream.fileno())
    with np.load(temporary, allow_pickle=False) as saved:
        if set(saved.files) != set(checked):
            raise ValueError("Incomplete numerical archive")
        for key, array in checked.items():
            if saved[key].shape != array.shape or saved[key].dtype != array.dtype:
                raise ValueError("Numerical archive schema changed")
    os.replace(temporary, path)


def check_record(folder, name="COMPLETED.json"):
    folder = Path(folder)
    record = json.loads((folder / name).read_text())
    if record.get("format") != FORMAT:
        raise ValueError("Unsupported trace format")
    for relative, expected in record["files"].items():
        p = Path(relative)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError("Unsafe trace path")
        target = folder / p
        if target.is_symlink() or not target.is_file() or digest(target) != expected:
            raise ValueError("Missing or altered complete trace: " + str(target))
    return record


def _source_paths():
    paths = [Path(__file__).resolve(), ROOT / "pyproject.toml"]
    paths += list((ROOT / "src/cora").rglob("*.py"))
    paths += list((ROOT / "third_party/JaxMARL/jaxmarl").rglob("*.py"))
    return sorted(set(paths))


def _runtime():
    import jax
    versions = {}
    for name in ("jax", "jaxlib", "jaxmarl", "flax", "numpy", "scipy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed as distribution"
    def git(*arguments):
        result = subprocess.run(["git", *arguments], cwd=ROOT, text=True, capture_output=True)
        return result.stdout.strip() if result.returncode == 0 else None
    return {
        "utc": now(), "python": sys.version, "versions": versions,
        "host": platform.node(), "platform": platform.platform(),
        "processor": platform.processor(), "cpu_count": os.cpu_count(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "devices": [str(d) for d in jax.devices()], "backend": jax.default_backend(),
        "jax_enable_x64": bool(jax.config.jax_enable_x64),
        "parallelism": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "XLA_FLAGS", "JAX_PLATFORMS")},
        "git_head": git("rev-parse", "HEAD"),
        "git_scientific_diff": git("diff", "--", "src/cora", "third_party/JaxMARL", "pyproject.toml", "scripts/generate_icaps_conditioned_values.py"),
        "command": sys.argv,
    }


def traced_simulator():
    """Use the same frozen-terminal transition convention as simulate()."""
    import jax
    import jax.numpy as jnp

    @partial(jax.jit, static_argnums=(0, 1, 5, 6))
    def batch(env, policy, states, keys, streams, horizon, gamma):
        def one(initial, key):
            def step(carry, _):
                state, key, hidden, dones, alive = carry
                key, action_key, step_key = jax.random.split(key, 3)
                observations = env.get_obs(state)
                actions, next_hidden = policy.act(observations, hidden, dones, action_key)
                _, raw_next, rewards, done, info = env.evaluation_step(step_key, state, actions)
                next_state = jax.tree.map(lambda new, old: jnp.where(alive, new, old), raw_next, state)
                raw_rewards = jnp.stack([rewards[a] for a in env.agents])
                reward = jnp.mean(raw_rewards) * alive
                dynamic = {name: getattr(state.env_state, name) for name in state.env_state.__dataclass_fields__ if name not in STATIC_FIELDS}
                next_dynamic = {name: getattr(next_state.env_state, name) for name in next_state.env_state.__dataclass_fields__ if name not in STATIC_FIELDS}
                row = {"state": dynamic, "next_state": next_dynamic, "observations": observations,
                       "actions": jnp.stack([actions[a] for a in env.agents]),
                       "rewards_by_agent": raw_rewards, "team_reward": reward,
                       "done_by_agent": jnp.stack([done[a] for a in env.agents]),
                       "done_all": done["__all__"], "info": info, "valid_transition": alive,
                       "controller_hidden": hidden, "controller_done_input": dones,
                       "action_key": action_key, "step_key": step_key}
                next_carry = (next_state, key, next_hidden, row["done_by_agent"], alive & ~done["__all__"])
                return next_carry, row
            carry = (initial, key, policy.initial_hidden(), jnp.zeros(env.num_agents, bool), jnp.array(True))
            final, rows = jax.lax.scan(step, carry, None, horizon)
            rows["return"] = jnp.sum(rows["team_reward"] * gamma ** jnp.arange(horizon))
            rows["final_hidden"] = final[2]
            return rows
        # Streams are also persisted explicitly; keys already contain fold_in(seed, stream).
        return jax.vmap(one)(states, keys)
    return batch


def flatten_trace(trace):
    import jax
    arrays, fields = {}, {}
    for number, (path, value) in enumerate(jax.tree_util.tree_flatten_with_path(trace)[0]):
        key = f"array_{number:04d}"
        arrays[key] = np.asarray(value)
        fields[key] = {"path": [getattr(entry, "key", getattr(entry, "name", str(entry))) for entry in path],
                       "shape": list(arrays[key].shape), "dtype": str(arrays[key].dtype)}
    return arrays, fields


def _swaps(permutation):
    seen, cycles = set(), 0
    for i in range(len(permutation)):
        if i not in seen:
            cycles += 1
            while i not in seen:
                seen.add(i)
                i = permutation[i]
    return len(permutation) - cycles


def run(output, blocks, scenes, seeds, batch=8, horizon=120, gamma=.99, role="pilot"):
    import jax
    import jax.numpy as jnp
    from cora.constrained.native import ConstrainedJaxNav, PERMUTATIONS

    if role not in ("pilot", "development", "final") or not blocks or any(b not in (2, 3) for b in blocks):
        raise ValueError("Explicit pilot/development/final role and two/three blocks required")
    if not scenes or any(s not in ("isolated", "shared") for s in scenes) or not seeds or min(seeds) < 0 or batch < 1:
        raise ValueError("Valid scene names, nonnegative seeds and positive batch required")
    if len(set(seeds)) != len(seeds) or len(set(scenes)) != len(scenes) or len(set(blocks)) != len(blocks):
        raise ValueError("Duplicate requested units")
    bounds = return_bounds(horizon, gamma)
    out = Path(output)
    cfg = {"blocks": blocks, "scenes": scenes, "seeds": seeds, "batch": batch,
           "horizon": horizon, "gamma": gamma, "role": role, "swap_cost": .01,
           "controller": "current", "workers": 1, "training_steps": 0}
    source_paths = _source_paths()
    sources = {str(p.relative_to(ROOT)): digest(p) for p in source_paths}
    runtime = _runtime()
    numerical_environment = {k: runtime[k] for k in ("versions", "backend", "jax_enable_x64")}
    fingerprint = identity({"config": cfg, "sources": sources, "environment": numerical_environment})
    if out.exists() and not (out / "manifest.json").exists() and any(out.iterdir()):
        raise ValueError("Unrecognized nonempty output directory")
    out.mkdir(parents=True, exist_ok=True)
    with lock(out / ".run.lock"):
        manifest_path = out / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest.get("fingerprint") != fingerprint:
                raise ValueError("Configuration, scientific sources or numerical environment changed: choose a new output")
            for rel, expected in sources.items():
                if digest(out / "sources" / rel) != expected:
                    raise ValueError("Archived scientific source altered")
            if (out / "COMPLETED.json").exists():
                check_record(out)
        else:
            for path in source_paths:
                dest = out / "sources" / path.relative_to(ROOT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
            atomic_json(manifest_path, {"format": FORMAT, "fingerprint": fingerprint, "config": cfg,
                                       "sources": sources, "environment": numerical_environment,
                                       "created_utc": now(), "return_bounds": bounds,
                                       "reference_only": True, "selector_access": "none"})
        session = out / "sessions" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8] + ".json")
        atomic_json(session, {**runtime, "state": "running"})
        total_wall, total_cpu = time.monotonic(), time.process_time()
        simulate_batch = traced_simulator()
        completed = []
        try:
            for count in blocks:
                for scene in scenes:
                    env = ConstrainedJaxNav(count, scene, horizon)
                    local_states = env.constraints.enumerate()
                    for seed in seeds:
                        target = out / f"{scene}_{count}" / f"seed_{seed}"
                        if (target / "COMPLETED.json").exists():
                            check_record(target)
                            alias = target.parent / f"seed_{seed}.json"
                            if not alias.is_file() or digest(alias) != digest(target / "values.json"):
                                raise ValueError("Missing or altered scalar alias for completed scene")
                            completed.append(str(target.relative_to(out)))
                            continue
                        target.mkdir(parents=True, exist_ok=True)
                        start_wall, start_cpu = time.monotonic(), time.process_time()
                        base = env.level(seed)
                        policy = env.policy(base, "current")
                        if policy.exploration != 0 or env._env.rew_lambda != 0 or not env._env.share_only_sparse or not env._env.evaporating:
                            raise ValueError("Declared deterministic return-bound conditions do not hold")
                        options = [env.organization_state(base, s) for s in local_states]
                        costs = .01 * np.array([sum(_swaps(PERMUTATIONS[k]) for k in s) for s in local_states])
                        static = {"map_data": base.env_state.map_data, "mission_goals": base.mission_goals,
                                  "local_states": local_states, "costs": costs,
                                  "assignments": np.stack([o.organization.assignments for o in options]),
                                  "roles": base.organization.roles,
                                  "organization_versions": np.array([o.organization.version for o in options]),
                                  "initial_positions": base.env_state.pos, "initial_theta": base.env_state.theta}
                        if (target / "static_record.json").exists():
                            check_record(target, "static_record.json")
                        else:
                            numeric_npz(target / "static.npz", static)
                            atomic_json(target / "static_record.json", {"format": FORMAT, "fingerprint": fingerprint,
                                        "files": {"static.npz": digest(target / "static.npz")}})
                        scene_files = {p: digest(target / p) for p in ("static.npz", "static_record.json")}
                        values, chunk_records = np.empty(len(options)), []
                        for begin in range(0, len(options), batch):
                            end = min(begin + batch, len(options))
                            name = f"episodes_{begin:05d}_{end:05d}"
                            chunk = target / name
                            if (chunk / "COMPLETED.json").exists():
                                record = check_record(chunk)
                            else:
                                chunk.mkdir(parents=True, exist_ok=True)
                                chunk_wall, chunk_cpu = time.monotonic(), time.process_time()
                                stack = jax.tree.map(lambda *xs: jnp.stack(xs), *options[begin:end])
                                streams = jnp.zeros(end - begin, dtype=jnp.uint32)
                                key = jax.random.fold_in(jax.random.PRNGKey(seed), 0)
                                keys = jnp.repeat(key[None], end - begin, axis=0)
                                trace = simulate_batch(env, policy, stack, keys, streams, horizon, gamma)
                                arrays, fields = flatten_trace(trace)
                                returns = np.asarray(trace["return"], float)
                                if np.any(returns < bounds["lower"] - 1e-5) or np.any(returns > bounds["upper"] + 1e-5):
                                    raise ValueError("Native return violates its established bound")
                                arrays.update(organization_indices=np.arange(begin, end), streams=np.asarray(streams), initial_keys=np.asarray(keys))
                                numeric_npz(chunk / "trace.npz", arrays)
                                metadata = {"format": FORMAT, "scene": scene, "blocks": count, "seed": seed, "fingerprint": fingerprint,
                                            "organization_indices": list(range(begin, end)), "returns": returns.tolist(),
                                            "episode_ids": [f"{scene}_{count}/seed_{seed}/organization_{i:05d}/stream_0" for i in range(begin, end)],
                                            "fields": fields, "padding": "valid_transition=False denotes terminal padding; padded rewards do not enter return",
                                            "wall_seconds": time.monotonic() - chunk_wall, "cpu_seconds": time.process_time() - chunk_cpu,
                                            "max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
                                atomic_json(chunk / "meta.json", metadata)
                                record = {**metadata, "files": {p.name: digest(p) for p in (chunk / "trace.npz", chunk / "meta.json")}}
                                atomic_json(chunk / "COMPLETED.json", record)
                            values[begin:end] = record["returns"]
                            chunk_records.append(record)
                            for filename in ("trace.npz", "meta.json", "COMPLETED.json"):
                                scene_files[f"{name}/{filename}"] = digest(chunk / filename)
                        value_record = {"format": FORMAT, "blocks": count, "scene": scene, "seed": seed,
                                    "states": [list(s) for s in local_states], "costs": costs.tolist(), "values": values.tolist(),
                                    "reference_only": True, "fingerprint": fingerprint, "role": role,
                                    "traces": str(target.relative_to(out))}
                        atomic_json(target / "values.json", value_record)
                        atomic_json(target.parent / f"seed_{seed}.json", value_record)
                        scene_files["values.json"] = digest(target / "values.json")
                        atomic_json(target / "COMPLETED.json", {"format": FORMAT, "files": scene_files,
                                    "scene": scene, "blocks": count, "seed": seed, "role": role, "fingerprint": fingerprint,
                                    "episodes": len(options), "queries_to_selectors": 0, "chunks": len(chunk_records),
                                    "wall_seconds_this_session": time.monotonic() - start_wall,
                                    "cpu_seconds_this_session": time.process_time() - start_cpu,
                                    "max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                                    "completed_utc": now()})
                        completed.append(str(target.relative_to(out)))
                        print(json.dumps({"completed": completed[-1], "episodes": len(options), "wall_seconds": time.monotonic() - start_wall}), flush=True)
                    jax.clear_caches()
            state = "complete"
        except BaseException as error:
            atomic_json(session, {**runtime, "state": "interrupted", "error": repr(error),
                        "wall_seconds": time.monotonic() - total_wall, "cpu_seconds": time.process_time() - total_cpu,
                        "max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024})
            raise
        atomic_json(session, {**runtime, "state": state, "wall_seconds": time.monotonic() - total_wall,
                    "cpu_seconds": time.process_time() - total_cpu,
                    "max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                    "disk_bytes": sum(p.stat().st_size for p in out.rglob("*") if p.is_file()),
                    "files": sum(p.is_file() for p in out.rglob("*"))})
        complete_files = {str(p.relative_to(out)): digest(p) for p in sorted(out.rglob("*"))
                          if p.is_file() and p != out / "COMPLETED.json" and p.name != ".run.lock" and ".writing-" not in p.name}
        atomic_json(out / "COMPLETED.json", {"format": FORMAT, "fingerprint": fingerprint,
                    "files": complete_files, "completed_scenes": completed, "utc": now()})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--blocks", type=int, nargs="+", default=[2])
    parser.add_argument("--scenes", nargs="+", choices=("isolated", "shared"), default=["isolated", "shared"])
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=120)
    parser.add_argument("--gamma", type=float, default=.99)
    parser.add_argument("--role", choices=("pilot", "development", "final"), required=True)
    args = parser.parse_args()
    run(args.output, args.blocks, args.scenes, args.seeds, args.batch, args.horizon, args.gamma, args.role)


if __name__ == "__main__":
    main()

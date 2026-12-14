"""Development-only collection of paired native calibration episodes.

This module produces the inputs consumed by calibration_manifest.  Integrity
checks do not establish a precommitted design, iid draws, physical support,
exchangeability, exact arithmetic or a complete end-to-end resource cost.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import socket
import time

import numpy as np

from .calibration_manifest import _scene_record
from .calibration_trace_bank import reconstruct_paired_bank
from .full_budget_pilot_protocol import episode_keys, validate_episode_partitions
from .isolated_budget import NORMALIZATION, catalogue_fingerprint, validate_reference_keys
from cora.server.storage import ROOT, atomic_json, digest


# Both the decision stream and the reference bank are materialized during
# disjointness checks. Bound them before generating keys or sets.
MAX_KEY_STREAM = 200_000


def _root(path):
    root = Path(path).resolve()
    for protected in ('outputs', 'imports', 'third_party'):
        if root.is_relative_to((ROOT / protected).resolve()):
            raise ValueError('Historical and vendored directories are read-only')
    return root


def _clock_id():
    # perf_counter_ns is system-wide on supported Linux machines. The boot ID
    # prevents mixing monotonic timestamps from different restarts.
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    host = socket.gethostname().strip()
    if not host or not boot:
        raise ValueError('A host and boot identifier are required for collection clocks')
    return f'linux-monotonic:{host}:{boot}'


def _evaluation(evaluation):
    if not isinstance(evaluation, dict):
        raise ValueError('A declared future evaluation is required')
    contexts = {'jaxnav': ('isolated', 'shared'), 'brasier': ('forecast_day', 'open_season')}
    domain, context = evaluation.get('domain'), evaluation.get('context')
    if domain not in contexts or context not in contexts[domain]:
        raise ValueError('Invalid evaluation domain or context')
    seed, horizon = evaluation.get('seed'), evaluation.get('horizon')
    budget = evaluation.get('total_data_budget')
    if (type(seed) is not int or not 0 <= seed < 2**31
            or type(horizon) is not int or horizon < 1
            or not isinstance(budget, dict) or set(budget) != {'episodes', 'steps'}
            or any(type(budget[k]) is not int or budget[k] < 0 for k in budget)):
        raise ValueError('Invalid evaluation seed, horizon or complete data budget')
    references = evaluation.get('reference_keys')
    if (budget['episodes'] > MAX_KEY_STREAM or not isinstance(references, list)
            or len(references) > MAX_KEY_STREAM):
        raise ValueError('Evaluation key stream exceeds the supported limit')
    validate_reference_keys(evaluation, evaluation.get('reference_keys'), [])
    return domain, context, seed, horizon


def _append(path, event):
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def collect_calibration_scene(root, adapter, *, draws, evaluation, max_episodes, max_steps):
    """Record one complete catalogue on paired keys, preserving failures.

    ``adapter`` must already be constructed.  Clock measurements therefore
    omit initialization and are explicitly incomplete. The output directory
    is exclusively created; a failed attempt is retained and cannot be resumed
    by overwriting it. The caller must freeze the wider protocol separately.
    """
    import jax

    domain, context, eval_seed, horizon = _evaluation(evaluation)
    seed = getattr(adapter, 'seed', None)
    if (type(seed) is not int or not 0 <= seed < 2**31 or seed == eval_seed
            or getattr(adapter, 'domain', None) != domain
            or getattr(adapter, 'profile', {}).get('context') != context
            or getattr(adapter, 'profile', {}).get('controller') != ('current' if domain == 'jaxnav' else 'scripted_fixed')
            or getattr(adapter, 'horizon', None) != horizon
            or getattr(adapter, 'gamma', None) != (.99 if domain == 'jaxnav' else 1.)):
        raise ValueError('Calibration adapter differs from the declared evaluation context')
    if type(draws) is not int or not 2 <= draws <= MAX_KEY_STREAM:
        raise ValueError('At least two paired keys and a supported key stream are required')
    # Refuse the requested size before expanding its key list. This prevents a
    # typo in draws from allocating an unbounded list despite a small budget.
    if (type(max_episodes) is not int or type(max_steps) is not int
            or draws > max_episodes or draws * horizon > max_steps):
        raise ValueError('The declared collection exceeds its data budget')
    keys = episode_keys(seed, domain, 'calibration', draws)
    decision = episode_keys(eval_seed, domain, 'decision', evaluation['total_data_budget']['episodes'])
    validate_episode_partitions(decision=decision, reference=evaluation['reference_keys'], calibration=keys)
    states = [list(s) for s in adapter.states]
    assignments = np.asarray(adapter.assignments).tolist()
    features = np.asarray(adapter.features, dtype=float)
    baseline = adapter.baseline
    limits = [float(adapter.low), float(adapter.high)]
    if (not states or len(states) != len(assignments) or features.ndim != 2
            or features.shape[0] != len(states) or not features.shape[1]
            or not np.isfinite(features).all() or type(baseline) is not int
            or not 0 <= baseline < len(states) or not np.isfinite(limits).all()
            or limits[0] >= limits[1]):
        raise ValueError('Invalid calibration catalogue or normalization')
    planned_episodes = len(states) * draws
    if (type(max_episodes) is not int or type(max_steps) is not int
            or planned_episodes > max_episodes or planned_episodes * horizon > max_steps):
        raise ValueError('The declared collection exceeds its data budget')
    root = _root(root)
    root.mkdir(parents=True, exist_ok=True)
    folder = root / f'{domain}_{context}_{seed}'
    folder.mkdir()  # no overwrite or retry in a partially completed folder
    label = folder.name
    status_path = folder / 'status.json'
    status = {'format': 'cora-calibration-collection-status-v1', 'status': 'running',
              'domain': domain, 'context': context, 'scene_seed': seed, 'horizon': horizon,
              'planned_episodes': planned_episodes, 'attempted_episodes': 0,
              'completed_episodes': 0, 'attempted_steps_upper_bound': 0,
              'independent_preregistration_verified': False, 'cost_complete': False,
              'confirmatory_use_authorized': False}
    atomic_json(status_path, status)
    wall0, cpu0 = time.perf_counter_ns(), time.process_time_ns()
    entries, reported = [], []
    scene = {'domain': domain, 'context': context, 'scene_seed': seed, 'horizon': horizon,
             'gamma': float(adapter.gamma), 'return_range': limits, 'states': states,
             'assignments': assignments, 'features': features.tolist(), 'baseline': baseline}
    try:
        clock = _clock_id()
        for org in range(len(states)):
            for col, key in enumerate(keys):
                path = folder / 'episodes' / f'organization_{org:05d}' / f'episode_{col:05d}'
                rel = str(path.relative_to(root))
                status['attempted_episodes'] += 1
                status['attempted_steps_upper_bound'] += horizon
                _append(folder / 'events.jsonl', {'status': 'attempted', 'organization_index': org,
                                                'episode_key': key, 'path': rel})
                atomic_json(status_path, status)
                value, _ = adapter.record(path, org, jax.random.PRNGKey(np.uint32(key)), 'calibration')
                if not math.isfinite(float(value)):
                    raise ValueError('Adapter returned a nonfinite normalized value')
                entry = {'organization_index': org, 'episode_key': key, 'path': rel,
                         'seal_sha256': digest(path / 'COMPLETED.json')}
                entries.append(entry)
                reported.append(float(value))
                _append(folder / 'events.jsonl', {'status': 'complete', **entry})
                status['completed_episodes'] += 1
                atomic_json(status_path, status)
        rebuilt = reconstruct_paired_bank(root, scene, keys, entries)
        if not np.allclose(rebuilt['returns'].reshape(-1), reported, rtol=0., atol=1e-10):
            raise ValueError('Adapter returns differ from reconstructed sealed traces')
        index_path, bank_path = folder / 'episodes.json', folder / 'bank.npz'
        atomic_json(index_path, {'format': 'cora-calibration-episode-index-v1', 'scene': scene,
                                 'episode_keys': keys, 'episodes': entries})
        with bank_path.open('xb') as bank:
            np.savez_compressed(bank, returns=rebuilt['returns'], episode_keys=rebuilt['episode_keys'],
                                step_counts=rebuilt['step_counts'])
        wall1, cpu1 = time.perf_counter_ns(), time.process_time_ns()
        trace_path = folder / 'trace.json'
        atomic_json(trace_path, {'format': 'cora-calibration-collection-trace-v1', 'status': 'complete',
            'domain': domain, 'context': context, 'horizon': horizon, 'normalization': NORMALIZATION,
            'scene_seed': seed, 'bank_sha256': digest(bank_path), 'wall_clock_id': clock,
            'wall_start_ns': wall0, 'wall_end_ns': wall1, 'cpu_start_ns': cpu0, 'cpu_end_ns': cpu1})
        metadata_path = folder / 'metadata.json'
        atomic_json(metadata_path, {'format': 'cora-calibration-scene-v1', 'domain': domain,
            'context': context, 'horizon': horizon, 'normalization': NORMALIZATION, 'scene_seed': seed,
            'states': states, 'features': features.tolist(), 'baseline': baseline,
            'catalogue_fingerprint': catalogue_fingerprint(adapter), 'bank_sha256': digest(bank_path),
            'trace_sha256': digest(trace_path), 'episode_index': f'{label}/episodes.json',
            'episode_index_sha256': digest(index_path)})
        item = {'metadata': f'{label}/metadata.json', 'bank': f'{label}/bank.npz',
                'trace': f'{label}/trace.json'}
        _scene_record(root, item, evaluation)
        status.update(status='complete', item=item, paired_alignment_verified=True,
                      event_log_sha256=digest(folder / 'events.jsonl'))
        atomic_json(status_path, status)
        return status
    except BaseException as error:
        interrupted = isinstance(error, (KeyboardInterrupt, SystemExit))
        status.update(status='interrupted' if interrupted else 'failed',
                      exception_type=type(error).__name__, error=str(error))
        atomic_json(status_path, status)
        raise


def write_calibration_index(root, items, evaluation):
    """Build a new input index only from complete, aligned, disjoint banks."""
    domain, _, eval_seed, _ = _evaluation(evaluation)
    root = _root(root)
    if not root.is_dir() or not isinstance(items, list) or not items:
        raise ValueError('A root and nonempty list of scene items are required')
    records = [_scene_record(root, item, evaluation) for item in items]
    if not all(row['paired_alignment_verified'] for row in records):
        raise ValueError('Every bank must match sealed episode traces')
    seeds = [row['scene_seed'] for row in records]
    if len(set(seeds)) != len(seeds) or eval_seed in seeds:
        raise ValueError('Calibration scene seeds must be distinct from evaluation')
    decision = episode_keys(eval_seed, domain, 'decision', evaluation['total_data_budget']['episodes'])
    calibration = sum((row['episode_keys'] for row in records), [])
    validate_episode_partitions(decision=decision, reference=evaluation['reference_keys'], calibration=calibration)
    index = root / 'index.json'
    with index.open('x', encoding='utf-8') as stream:
        json.dump({'format': 'cora-calibration-input-v1', 'scenes': items}, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return index

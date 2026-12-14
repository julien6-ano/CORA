"""Independent, exhaustive reference collection for a single native scene.

This development instrument never supplies references to a selector. The
caller must fix the complete reference key bank before observing decisions.
File integrity and identifiers do not establish preregistration, iid sampling,
physical support, or numerical correctness of the simulator.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from .isolated_budget import catalogue_fingerprint, validate_reference_keys
from .native_identity import native_execution_identity, validate_native_execution_identity
from ..server.storage import atomic_json, digest, verify_unit


def reference_plan(spec, *, reference_keys, alpha_family, family_scene_count):
    """Prepare a frozen all-reachable-target reference plan, without outcomes.

    ``alpha_family`` is divided by the number of scene units in the full
    predeclared family. The caller must independently verify that no additional
    scenes or comparisons consume this same error budget. The returned spec
    can be passed to the selector launcher *before* any decision observations.
    """
    if not isinstance(spec, dict) or spec.get('format') != 'cora-isolated-budget-worker-v1':
        raise ValueError('A native isolated-worker specification is required')
    if spec.get('intended_use', 'development') != 'development':
        raise ValueError('Only development use is currently supported')
    contexts = {'jaxnav': ('isolated', 'shared'), 'brasier': ('forecast_day', 'open_season')}
    if (spec.get('domain') not in contexts or spec.get('context') not in contexts[spec['domain']]
            or type(spec.get('seed')) is not int or not 0 <= spec['seed'] < 2**31
            or type(spec.get('horizon')) is not int or spec['horizon'] < 1):
        raise ValueError('A valid domain, context, scene seed and horizon are required')
    budget = spec.get('total_data_budget')
    if (not isinstance(budget, dict) or set(budget) != {'episodes', 'steps'}
            or any(type(budget[k]) is not int or budget[k] < 0 for k in budget)):
        raise ValueError('A finite integer decision budget is required')
    if type(family_scene_count) is not int or family_scene_count < 1:
        raise ValueError('The complete reference family size must be positive')
    if isinstance(alpha_family, bool) or not isinstance(alpha_family, (int, float)) or not 0 < alpha_family < 1:
        raise ValueError('A family reference error probability in (0,1) is required')
    if not isinstance(reference_keys, list) or not reference_keys:
        raise ValueError('At least one predeclared reference key is required')
    if float(alpha_family) / family_scene_count <= 0:
        raise ValueError('The scene-level error probability is numerically zero')
    result_spec = {**spec, 'reference_keys': list(reference_keys)}
    validate_reference_keys(result_spec, result_spec['reference_keys'], [])
    return {'format': 'cora-exhaustive-reference-plan-v1', 'status': 'development',
            'spec': result_spec, 'target_rule': 'all_reachable',
            'alpha_reference_family': float(alpha_family),
            'reference_family_scene_count': family_scene_count,
            'alpha_reference_scene': float(alpha_family) / family_scene_count,
            'reference_keys': list(reference_keys),
            'family_and_predecision_freeze_verified': False}


def _validate_plan(plan):
    if not isinstance(plan, dict) or plan.get('format') != 'cora-exhaustive-reference-plan-v1':
        raise ValueError('Invalid reference plan')
    spec = plan.get('spec')
    rebuilt = reference_plan(spec, reference_keys=plan.get('reference_keys'),
        alpha_family=plan.get('alpha_reference_family'),
        family_scene_count=plan.get('reference_family_scene_count'))
    if plan != rebuilt:
        raise ValueError('Reference plan has changed or contains undeclared fields')
    return spec


def _validated_native_episode(folder, adapter, spec, index, key, *, phase='reference'):
    """Check a sealed unit and its declared identity, including its PRNG key."""
    import jax

    summary = verify_unit(folder)
    episode = json.loads((folder / 'episode.json').read_text())
    metadata = summary.get('metadata')
    if phase not in ('reference', 'decision'):
        raise ValueError('Unsupported native episode phase')
    expected = {'phase': phase, 'organization_index': index,
                'local_states': list(adapter.states[index]),
                'assignments': adapter.assignments[index].tolist(),
                'instance_seed': spec['seed'], 'domain': spec['domain']}
    if metadata != expected or episode.get('metadata') != expected:
        raise ValueError('Sealed reference metadata does not match the requested organization')
    if (summary.get('steps') != spec['horizon'] or episode.get('horizon') != spec['horizon']
            or episode.get('gamma') != adapter.gamma):
        raise ValueError('Reference trace horizon differs from the frozen plan')
    prng = jax.random.PRNGKey(np.uint32(key))
    # BRASIER records the reset subkey, whereas JaxNav records the input key.
    recorded_key = jax.random.split(prng)[0] if spec['domain'] == 'brasier' else prng
    if episode.get('initial_prng_key') != np.asarray(recorded_key).tolist():
        raise ValueError('Reference trace PRNG key differs from the declared bank')
    with np.load(folder / 'initial.npz', allow_pickle=False) as initial:
        if spec['domain'] == 'jaxnav':
            actual_assignments = np.asarray(initial['.organization.assignments'])
        else:
            actual_assignments = np.concatenate((np.asarray(initial['.drone_mission']),
                                                 np.asarray(initial['.ff_mission'])))
    if not np.array_equal(actual_assignments, adapter.assignments[index]):
        raise ValueError('Reference initial state has different mission assignments')
    raw = float(summary['return'])
    # The seal alone covers the summary and files, not their semantic
    # consistency. Recompute the discounted return from contiguous rewards.
    chunks = json.loads((folder / 'chunks.json').read_text())
    if chunks.get('complete') is not True or not isinstance(chunks.get('chunks'), list):
        raise ValueError('Reference reward trace is incomplete')
    offset, replayed = 0, 0.
    for chunk in chunks['chunks']:
        if (type(chunk.get('start')) is not int or chunk['start'] != offset
                or type(chunk.get('steps')) is not int or chunk['steps'] < 1):
            raise ValueError('Reference reward chunks are not contiguous')
        from ..server.storage import safe_relative
        chunk_path = folder / safe_relative(chunk['file'])
        constant = chunk.get('constants', {}).get("['mean_reward']")
        if constant is not None:
            constant_path = folder / safe_relative(constant['file'])
            with np.load(constant_path, allow_pickle=False) as archive:
                rewards = np.broadcast_to(np.asarray(archive[constant['key']]), (chunk['steps'],))
        else:
            with np.load(chunk_path, allow_pickle=False) as archive:
                rewards = np.asarray(archive["['mean_reward']"])
        if rewards.shape != (chunk['steps'],) or not np.isfinite(rewards).all():
            raise ValueError('Reference reward trace has invalid values or shape')
        replayed += float(rewards @ (adapter.gamma ** np.arange(offset, offset + chunk['steps'])))
        offset += chunk['steps']
    if (offset != spec['horizon'] or chunks.get('recorded_steps') != spec['horizon']
            or not math.isfinite(raw) or not math.isclose(raw, replayed, rel_tol=0., abs_tol=1e-8)):
        raise ValueError('Sealed reference return does not match the recorded rewards')
    value = (raw - float(adapter.low)) / (float(adapter.high) - float(adapter.low))
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('Reference return violates the declared normalized support')
    return value, digest(folder / 'COMPLETED.json')



def audit_decision_episodes(spec, worker_result, method_dir, *, require_budget_validation=False):
    """Check successful decision observations against sealed native episodes.

    Keys are reconstructed as the declared decision stream only after each
    episode's recorded JAX input (or BRASIER reset subkey) matches that stream.
    The optional strict mode also checks the declared access rule, reachable
    selection, phase counts, attested calibration costs and their common data
    budget. This is consistency checking, not evidence that preparation is
    complete or that runtime, GPU and child costs are equal. The default legacy
    mode does not check access, selected target or full preparation accounting.
    Neither mode establishes randomness, iid, authenticated chronology,
    absence of unlogged calls, or the physical simulator.
    """
    from .full_budget_pilot_protocol import episode_keys

    if not isinstance(worker_result, dict):
        raise ValueError('A successful worker result is required')
    identity = worker_result.get('native_execution_identity')
    native_hash = validate_native_execution_identity(identity)
    payload = identity['payload']
    if (payload.get('domain') != spec['domain'] or payload.get('context') != spec['context']
            or payload.get('scene_seed') != spec['seed'] or payload.get('horizon') != spec['horizon']):
        raise ValueError('Decision identity differs from the declared scene')
    selection = worker_result.get('selection')
    if not isinstance(selection, dict) or selection.get('status') != 'ok':
        raise ValueError('A successful selection is required for key audit')
    queries = selection.get('queries')
    if not isinstance(queries, list):
        raise ValueError('The complete decision query list is required')
    accessible = None
    if require_budget_validation:
        if type(require_budget_validation) is not bool:
            raise ValueError('require_budget_validation must be boolean')
        from .isolated_budget import _calibration, validate_spec
        from ..benchmarks.resource_accounting import ALL_PHASES, METHOD_PHASES
        validate_spec(spec)
        targets, baseline = payload.get('targets'), payload.get('baseline')
        if (not isinstance(targets, list) or not targets
                or any(type(i) is not int or not 0 <= i < len(payload['states']) for i in targets)
                or len(set(targets)) != len(targets) or baseline not in targets
                or type(selection.get('selected_index')) is not int
                or selection['selected_index'] not in targets):
            raise ValueError('Selected organization is not a reachable target')
        hidden = set() if spec['access'] == 'full' else set(
            [i for i in range(len(payload['states'])) if i != baseline][-2:])
        accessible = set(range(len(payload['states']))) - hidden
        resources = worker_result.get('resources')
        if not isinstance(resources, dict) or resources.get('data_budget') != spec['total_data_budget']:
            raise ValueError('Decision resource budget differs from the frozen spec')
        phases, total = resources.get('data_by_phase'), resources.get('method_data')
        if not isinstance(phases, dict) or set(phases) != ALL_PHASES or not isinstance(total, dict):
            raise ValueError('Complete declared data accounting is required')
        for phase in ALL_PHASES:
            item = phases[phase]
            if (not isinstance(item, dict) or set(item) != {'episodes', 'steps'}
                    or any(type(item[k]) is not int or item[k] < 0 for k in ('episodes', 'steps'))):
                raise ValueError('Invalid declared phase data counts')
        calibration = _calibration(spec)
        if (phases['calibration'] != {k: calibration[k] for k in ('episodes', 'steps')}
                or any(phases[p] != {'episodes': 0, 'steps': 0} for p in ('training', 'tuning', 'reference'))):
            raise ValueError('Preparation or reference phase data disagree with the frozen spec')
        if (set(total) != {'episodes', 'steps'} or
                any(type(total[k]) is not int or total[k] != sum(phases[p][k] for p in METHOD_PHASES)
                    or total[k] > spec['total_data_budget'][k] for k in ('episodes', 'steps'))):
            raise ValueError('Method data totals are inconsistent or exceed the budget')
    elif type(require_budget_validation) is not bool:
        raise ValueError('require_budget_validation must be boolean')
    resource = worker_result.get('resources', {}).get('data_by_phase', {}).get('decision')
    if (not isinstance(resource, dict) or type(resource.get('episodes')) is not int
            or type(resource.get('steps')) is not int or resource['episodes'] != len(queries)
            or resource['steps'] != len(queries) * spec['horizon']):
        raise ValueError('Decision episode accounting disagrees with queries')
    if len(queries) > spec['total_data_budget']['episodes']:
        raise ValueError('Decision query count exceeds the declared budget')
    keys = episode_keys(spec['seed'], spec['domain'], 'decision', len(queries))
    method_dir = Path(method_dir)
    episode_root = method_dir / 'episodes'
    if episode_root.is_symlink() or (episode_root.exists() and not episode_root.is_dir()):
        raise ValueError('Unsafe decision episode directory')
    expected = {f'query_{i:04d}' for i in range(len(queries))}
    actual = {p.name for p in episode_root.iterdir()} if episode_root.exists() else set()
    if actual != expected:
        raise ValueError('Decision episode traces are missing or unexpected')
    adapter = SimpleNamespace(states=[tuple(x) for x in payload['states']],
                              assignments=np.asarray(payload['assignments']),
                              low=payload['return_range'][0], high=payload['return_range'][1],
                              gamma=payload['gamma'])
    for step, (query, key) in enumerate(zip(queries, keys)):
        if (not isinstance(query, dict) or type(query.get('step')) is not int or query['step'] != step
                or type(query.get('index')) is not int or not 0 <= query['index'] < len(adapter.states)
                or isinstance(query.get('value'), bool) or not isinstance(query.get('value'), (int, float))
                or not math.isfinite(query['value'])):
            raise ValueError('Malformed or unordered decision query')
        if accessible is not None and query['index'] not in accessible:
            raise ValueError('A decision query violates the declared access condition')
        folder = episode_root / f'query_{step:04d}'
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError('Unsafe or missing decision episode trace')
        value, _ = _validated_native_episode(folder, adapter, spec, query['index'], key, phase='decision')
        if not math.isclose(value, query['value'], rel_tol=0., abs_tol=1e-12):
            raise ValueError('Decision observation differs from the sealed episode')
    validate_reference_keys(spec, spec.get('reference_keys'), keys)
    return {'native_identity_sha256': native_hash, 'decision_keys': keys,
            'episodes_verified': len(keys),
            'declared_data_budget_consistent': require_budget_validation,
            'full_budget_fairness_verified': False,
            'scope': 'sealed episode key consistency only; no iid, physical or chronology guarantee'}


def _append_event(path, event):
    # One small append per event avoids rewriting an ever-growing list of all
    # episodes after every rollout. A crash leaves the raw units and attempted
    # events visible; a running manifest is never interpreted as complete.
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def collect_reference(plan, adapter, output, *, recorder=None):
    """Record all reachable organizations on the entire fixed key bank.

    ``recorder`` is an injectable episode callback for tests; by default the
    native adapter records a sealed episode. Attempted episodes are charged
    before the callback. Failures are retained and cannot yield intervals.
    Joint Hoeffding bounds use independent columns and bounded [0,1] returns;
    rows may share a key. This checks observed support, not physical bounds.
    """
    import jax

    spec = _validate_plan(plan)
    output = Path(output)
    if output.exists():
        raise FileExistsError('Refusing to overwrite an existing reference collection')
    output.mkdir(parents=True)
    manifest_path = output / 'reference.json'
    manifest = {'format': 'cora-exhaustive-reference-v1', 'status': 'running',
                'plan_sha256': hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(',', ':'),
                                                        allow_nan=False).encode()).hexdigest(),
                'domain': spec['domain'], 'context': spec['context'], 'scene_seed': spec['seed'],
                'reference_only': True, 'selector_outcomes_used_for_reference_design': False,
                'family_and_predecision_freeze_verified': False,
                'support_and_iid_verified': False, 'formal_arithmetic_verified': False,
                'attempted_episodes': 0, 'completed_episodes': 0,
                'attempted_steps_upper_bound': 0, 'event_log': 'reference_events.jsonl'}
    atomic_json(manifest_path, manifest)
    completed = []
    wall0, cpu0 = time.perf_counter(), time.process_time()
    try:
        expected_controller = 'current' if spec['domain'] == 'jaxnav' else 'scripted_fixed'
        expected_gamma = .99 if spec['domain'] == 'jaxnav' else 1.
        if (getattr(adapter, 'domain', None) != spec['domain'] or adapter.seed != spec['seed']
                or adapter.profile['context'] != spec['context'] or adapter.horizon != spec['horizon']
                or adapter.profile['controller'] != expected_controller or adapter.gamma != expected_gamma):
            raise ValueError('Reference adapter differs from the frozen scene')
        if not math.isfinite(float(adapter.low)) or not math.isfinite(float(adapter.high)) or adapter.low >= adapter.high:
            raise ValueError('Invalid normalization support')
        targets = tuple(sorted(adapter.targets))
        if (not targets or len(set(targets)) != len(targets)
                or any(type(t) is not int or not 0 <= t < len(adapter.states) for t in targets)
                or adapter.baseline not in targets):
            raise ValueError('Invalid reachable target set')
        costs = np.asarray(adapter.costs, dtype=float)
        if (costs.shape != (len(adapter.states),) or not np.isfinite(costs[list(targets)]).all()
                or np.any(costs[list(targets)] < 0) or costs[adapter.baseline] != 0):
            raise ValueError('Each reachable target needs a finite nonnegative cost')
        native_identity = native_execution_identity(adapter)
        keys = plan['reference_keys']
        validate_reference_keys(spec, keys, [])
        returns = np.empty((len(targets), len(keys)), dtype=float)
        call = recorder or adapter.record
        for row, index in enumerate(targets):
            for col, key in enumerate(keys):
                folder = output / 'episodes' / f'organization_{index:05d}' / f'episode_{col:05d}'
                manifest['attempted_episodes'] += 1
                manifest['attempted_steps_upper_bound'] += spec['horizon']
                _append_event(output / manifest['event_log'], {'status': 'attempted',
                    'organization_index': index, 'key': key, 'path': str(folder.relative_to(output))})
                atomic_json(manifest_path, manifest)
                reported, _ = call(folder, index, jax.random.PRNGKey(np.uint32(key)), 'reference')
                value, seal_hash = _validated_native_episode(folder, adapter, spec, index, key)
                if not math.isfinite(float(reported)) or not np.isclose(reported, value, rtol=0, atol=1e-12):
                    raise ValueError('Adapter return differs from sealed normalized result')
                returns[row, col] = value
                entry = {'organization_index': index, 'key': key,
                         'path': str(folder.relative_to(output)), 'seal_sha256': seal_hash}
                completed.append(entry)
                _append_event(output / manifest['event_log'], {'status': 'complete', **entry})
                manifest['completed_episodes'] += 1
                atomic_json(manifest_path, manifest)
        # Union bound across all target means for this scene. The family scene
        # allocation was fixed in the plan; paired rows need not be independent.
        radius = math.sqrt(math.log(2 * len(targets) / plan['alpha_reference_scene']) / (2 * len(keys)))
        mean = returns.mean(axis=1)
        manifest.update(status='complete', target_indices=list(targets),
            baseline_index=int(adapter.baseline), catalogue_fingerprint=catalogue_fingerprint(adapter),
            native_execution_identity=native_identity,
            target_costs=costs[list(targets)].tolist(), keys=list(keys),
            means=mean.tolist(), lower=np.maximum(0., mean - radius).tolist(),
            upper=np.minimum(1., mean + radius).tolist(), radius=radius,
            alpha_reference_scene=plan['alpha_reference_scene'],
            reference_data_cost={'episodes': int(returns.size),
                                 'steps_upper_bound': int(returns.size * spec['horizon'])},
            interval_scope='conditional on independent reference keys, bounded returns and numerical accuracy; not a per-trajectory guarantee')
    except Exception as error:
        manifest.update(status='failed', exception_type=type(error).__name__, error=str(error))
    manifest['episodes'] = completed
    event_path = output / manifest['event_log']
    manifest['event_log_sha256'] = digest(event_path) if event_path.exists() else None
    manifest['wall_seconds_including_trace_io'] = time.perf_counter() - wall0
    manifest['process_cpu_seconds'] = time.process_time() - cpu0
    manifest['resource_scope'] = 'reference only; process CPU and elapsed time; GPU and children unmeasured'
    atomic_json(manifest_path, manifest)
    return manifest


def paired_scene_record(reference, selections, *, scene_id):
    """Reindex reachable targets for the paired-family analysis.

    ``selections`` maps method names to their recorded status and original
    native selected index. Failed/missing methods are omitted, so the paired
    analyzer blocks only comparisons requiring them; they are also reported
    explicitly. A failed or incomplete reference blocks the entire scene.
    Source integrity and the external coverage assumptions remain the caller's
    responsibility and are never inferred from this conversion.
    """
    if not isinstance(scene_id, str) or not scene_id:
        raise ValueError('A nonempty scene identifier is required')
    if not isinstance(reference, dict) or reference.get('format') != 'cora-exhaustive-reference-v1':
        raise ValueError('A reference collection manifest is required')
    if not isinstance(selections, dict) or not selections:
        raise ValueError('Recorded method selections are required')
    if reference.get('status') != 'complete':
        return {'scene': scene_id, 'status': 'failed', 'failure': 'reference_incomplete'}
    if reference.get('adapter_against_decision_catalogue_verified') is not True:
        raise ValueError('Reference and decision native identities were not verified')
    identity_hash = validate_native_execution_identity(reference.get('native_execution_identity'))
    targets = reference.get('target_indices')
    if (not isinstance(targets, list) or not targets or any(type(i) is not int or i < 0 for i in targets)
            or len(set(targets)) != len(targets) or reference.get('baseline_index') not in targets):
        raise ValueError('Invalid reference target map')
    payload = reference['native_execution_identity']['payload']
    if targets != sorted(payload.get('targets', [])) or reference['baseline_index'] != payload.get('baseline'):
        raise ValueError('Reference targets or status quo differ from the native identity')
    lo, hi, costs = (np.asarray(reference.get(key), dtype=float) for key in ('lower', 'upper', 'target_costs'))
    if (lo.shape != (len(targets),) or hi.shape != lo.shape or costs.shape != lo.shape
            or not np.isfinite(lo).all() or not np.isfinite(hi).all() or not np.isfinite(costs).all()
            or np.any(lo < 0) or np.any(hi > 1) or np.any(lo > hi) or np.any(costs < 0)
            or costs[targets.index(reference['baseline_index'])] != 0):
        raise ValueError('Invalid finite reference bounds or costs')
    native_costs = payload.get('normalized_costs', [])
    if len(native_costs) <= max(targets) or any(native_costs[t] != costs[i] for i, t in enumerate(targets)):
        raise ValueError('Reference costs differ from the native identity')
    index = {value: i for i, value in enumerate(targets)}
    selected, failed = {}, []
    for method, result in selections.items():
        if not isinstance(method, str) or not method or not isinstance(result, dict):
            raise ValueError('Each method needs an explicit result record')
        if result.get('status') != 'ok':
            failed.append(method)
            continue
        if result.get('native_identity_sha256') != identity_hash:
            raise ValueError('A decision native identity differs from the reference')
        chosen = result.get('selected_index')
        if type(chosen) is not int or chosen not in index:
            raise ValueError('A selected organization is not a reachable reference target')
        selected[method] = index[chosen]
    return {'scene': scene_id, 'status': 'ok', 'selected': selected,
            'failed_methods': failed, 'lower': lo.tolist(), 'upper': hi.tolist(),
            'costs': costs.tolist(), 'reachable': [True] * len(targets),
            'target_indices': list(targets), 'baseline': index[reference['baseline_index']],
            'reference_coverage_verified': False}


def audit_collected_reference(plan, reference, collection_dir):
    """Recompute the complete reference from sealed episode traces.

    This verifies internal identity, keys, assignments, rewards and summary
    arithmetic, not physical reproducibility, independent collection, support,
    preregistration or an externally authenticated chain of custody.
    """
    spec = _validate_plan(plan)
    if not isinstance(reference, dict) or reference.get('status') != 'complete':
        raise ValueError('A complete reference collection is required')
    identity_hash = validate_native_execution_identity(reference.get('native_execution_identity'))
    payload = reference['native_execution_identity']['payload']
    if (payload.get('domain') != spec['domain'] or payload.get('context') != spec['context']
            or payload.get('scene_seed') != spec['seed'] or payload.get('horizon') != spec['horizon']):
        raise ValueError('Reference identity differs from the frozen scene')
    canonical = json.dumps(plan, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if reference.get('plan_sha256') != hashlib.sha256(canonical).hexdigest():
        raise ValueError('Reference plan digest mismatch')
    targets = sorted(payload['targets']); keys = plan['reference_keys']
    if (reference.get('target_indices') != targets or reference.get('keys') != keys
            or reference.get('baseline_index') != payload['baseline']
            or reference.get('target_costs') != [payload['normalized_costs'][i] for i in targets]
            or reference.get('alpha_reference_scene') != plan['alpha_reference_scene']):
        raise ValueError('Reference targets, keys, costs or risk allocation differ from the plan')
    expected_count = len(targets) * len(keys)
    if (reference.get('attempted_episodes') != expected_count or reference.get('completed_episodes') != expected_count
            or reference.get('attempted_steps_upper_bound') != expected_count * spec['horizon']
            or reference.get('reference_data_cost') != {'episodes': expected_count,
                                                         'steps_upper_bound': expected_count * spec['horizon']}):
        raise ValueError('Reference episode or step accounting is inconsistent')
    entries = reference.get('episodes')
    if not isinstance(entries, list) or len(entries) != expected_count:
        raise ValueError('Reference episode list is incomplete')
    collection_dir = Path(collection_dir)
    event_path = collection_dir / 'reference_events.jsonl'
    if event_path.is_symlink() or digest(event_path) != reference.get('event_log_sha256'):
        raise ValueError('Reference event log differs from its manifest')
    events = [json.loads(line) for line in event_path.read_text().splitlines()]
    if len(events) != 2 * expected_count:
        raise ValueError('Reference event log is incomplete')
    states = [tuple(x) for x in payload['states']]
    adapter = SimpleNamespace(states=states, assignments=np.asarray(payload['assignments']),
                              low=payload['return_range'][0], high=payload['return_range'][1],
                              gamma=payload['gamma'])
    values = np.empty((len(targets), len(keys)), dtype=float)
    for i, index in enumerate(targets):
        for j, key in enumerate(keys):
            position = i * len(keys) + j
            expected_path = f'episodes/organization_{index:05d}/episode_{j:05d}'
            entry = entries[position]
            if (not isinstance(entry, dict) or entry.get('organization_index') != index
                    or entry.get('key') != key or entry.get('path') != expected_path):
                raise ValueError('Reference episode order or identity differs from the plan')
            attempt = {'status': 'attempted', 'organization_index': index, 'key': key, 'path': expected_path}
            if events[2 * position] != attempt or events[2 * position + 1] != {'status': 'complete', **entry}:
                raise ValueError('Reference event log does not match the episode list')
            folder = collection_dir / expected_path
            value, seal_hash = _validated_native_episode(folder, adapter, spec, index, key)
            if seal_hash != entry.get('seal_sha256'):
                raise ValueError('Reference episode seal differs from its manifest')
            values[i, j] = value
    radius = math.sqrt(math.log(2 * len(targets) / plan['alpha_reference_scene']) / (2 * len(keys)))
    mean = values.mean(axis=1)
    for key, expected in (('means', mean), ('lower', np.maximum(0., mean - radius)),
                          ('upper', np.minimum(1., mean + radius))):
        actual = np.asarray(reference.get(key), dtype=float)
        if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.allclose(actual, expected, rtol=0., atol=1e-12):
            raise ValueError(f'Reference {key} differs from the sealed episodes')
    if not math.isclose(reference.get('radius', float('nan')), radius, rel_tol=0., abs_tol=1e-12):
        raise ValueError('Reference radius differs from the frozen allocation')
    return {'native_identity_sha256': identity_hash, 'episodes_verified': expected_count,
            'scope': 'sealed trace consistency only; no physical, iid or preregistration guarantee'}

"""Conservative preflight of a planned family of isolated-budget scenes.

This checks declared keys and budgets, not actual execution, IID sampling,
preregistration or physical assumptions. It is not a confirmatory protocol.
Intentional pairing within a scene and exact reuse of a shared calibration
record are permitted; any other key reuse across scene units is rejected.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .full_budget_pilot_protocol import episode_keys
from .isolated_budget import METHODS, validate_spec


def audit_family_key_plan(specs, *, expected_methods, expected_views, max_planned_keys=5_000_000):
    """Check all planned streams and calibration pools before collection.

    ``specs`` is the complete list of isolated worker specifications, and
    ``expected_views`` independently declares every planned (domain, context,
    seed, access) view. Each
    method is listed for every physical scene and access view. Methods and
    access views of one ``(domain, context, seed)`` share the same planned
    decision stream and reference bank. Different physical scene identities
    must use disjoint streams, including across domains and contexts. The same
    calibration evidence hash may be shared; different evidence records
    sharing any episode keys are conservatively rejected. Different pools
    may still use the same calibration scene with distinct episode keys;
    this is not evidence that the pools are independent.

    Matching keys do not establish independence or honest provenance, and
    disjoint keys are not a proof of independence. Actual traces, complete
    source and calibration provenance, and freeze chronology need separate
    checks. This deliberately does not authorize confirmatory use.
    """
    if not isinstance(specs, (list, tuple)) or not specs:
        raise ValueError('A complete nonempty family of worker specifications is required')
    if (not isinstance(expected_methods, (list, tuple)) or len(expected_methods) < 2
            or any(not isinstance(m, str) or m not in METHODS for m in expected_methods)
            or len(set(expected_methods)) != len(expected_methods)):
        raise ValueError('Declare at least two distinct supported methods')
    if not isinstance(expected_views, (list, tuple)) or not expected_views:
        raise ValueError('Declare every expected scene and access view')
    declared_views = []
    for view in expected_views:
        if (not isinstance(view, (list, tuple)) or len(view) != 4
                or not isinstance(view[0], str) or not isinstance(view[1], str)
                or type(view[2]) is not int or view[2] < 0
                or not isinstance(view[3], str)):
            raise ValueError('Invalid expected scene and access view')
        declared_views.append(tuple(view))
    if len(set(declared_views)) != len(declared_views):
        raise ValueError('Duplicate expected scene and access view')
    if type(max_planned_keys) is not int or max_planned_keys < 1:
        raise ValueError('The key-audit size limit must be a positive integer')
    expected = set(expected_methods)
    scenes, views, groups, pools = {}, {}, {}, {}
    source_files = {}
    planned_size = 0
    for spec in specs:
        if not isinstance(spec, dict):
            raise ValueError('Each worker specification must be a dictionary')
        proposed_budget = spec.get('total_data_budget')
        if (isinstance(proposed_budget, dict) and type(proposed_budget.get('episodes')) is int
                and proposed_budget['episodes'] > max_planned_keys):
            raise ValueError('The family exceeds the explicit key-audit size limit')
        validate_spec(spec)
        if spec['method'] not in expected:
            raise ValueError('A worker method is absent from the declared family')
        identity = (spec['domain'], spec['context'], spec['seed'])
        view = (*identity, spec['access'])
        comparison = (spec['domain'], spec['context'], spec['access'])
        signature = (spec['horizon'], spec['total_data_budget']['episodes'],
                     spec['total_data_budget']['steps'])
        if comparison in groups and groups[comparison] != signature:
            raise ValueError('A comparison context has inconsistent budgets or horizons')
        groups[comparison] = signature
        if spec['method'] in views.setdefault(view, set()):
            raise ValueError('Duplicate method within a scene and access view')
        views[view].add(spec['method'])
        reference = tuple(spec['reference_keys'])
        if not reference:
            raise ValueError('A paired evaluation requires a nonempty reference key bank')
        if identity not in scenes:
            planned_size += spec['total_data_budget']['episodes'] + len(reference)
            if planned_size > max_planned_keys:
                raise ValueError('The family exceeds the explicit key-audit size limit')
        decision = tuple(episode_keys(spec['seed'], spec['domain'], 'decision',
                                      spec['total_data_budget']['episodes']))
        scene_data = (spec['horizon'], decision, reference)
        if identity in scenes and scenes[identity] != scene_data:
            raise ValueError('Access views of one scene must share planned keys and horizon')
        scenes[identity] = scene_data

        calibration = spec['preparation']['calibration']
        if calibration.get('status') == 'measured_independent':
            path = Path(calibration['evidence'])
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest != calibration['sha256']:
                raise ValueError('Calibration evidence changed during family audit')
            record = json.loads(raw)
            source_files[path] = digest
            payload = (record['domain'], record['context'], tuple(record['scene_seeds']),
                       tuple(record['episode_keys']))
            if digest in pools and pools[digest] != payload:
                raise ValueError('Shared calibration evidence differs across uses')
            if digest not in pools:
                planned_size += len(payload[3])
                if planned_size > max_planned_keys:
                    raise ValueError('The family exceeds the explicit key-audit size limit')
            pools[digest] = payload

    if set(views) != set(declared_views):
        raise ValueError('Worker specifications do not match the complete expected view family')
    if any(methods != expected for methods in views.values()):
        raise ValueError('Some scene views do not contain the complete declared method family')
    declared_size = sum(len(data[1]) + len(data[2]) for data in scenes.values())
    declared_size += sum(len(pool[3]) for pool in pools.values())
    if declared_size > max_planned_keys:
        raise ValueError('The family exceeds the explicit key-audit size limit')

    owners = {}
    def claim(keys, owner):
        for key in keys:
            if key in owners:
                raise ValueError(f'Planned key reuse across independent banks: {owners[key]} and {owner}')
            owners[key] = owner

    for identity, (_, decision, reference) in scenes.items():
        claim(decision, ('decision', *identity))
        claim(reference, ('reference', *identity))
    # Scene generators may reuse the same underlying seed across contexts.
    # Episode-key separation alone does not establish that calibration and
    # evaluation scenes are distinct, so compare scene seeds per simulator.
    evaluation_scene_seeds = {(domain, seed) for domain, _, seed in scenes}
    for digest, (domain, _context, calibration_scenes, keys) in pools.items():
        for seed in calibration_scenes:
            if (domain, seed) in evaluation_scene_seeds:
                raise ValueError('A calibration scene is also an evaluation scene in the family '
                                 '(same domain and seed, possibly a different context)')
        claim(keys, ('calibration', digest))
    for path, digest in source_files.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('Calibration evidence changed during family audit')
    canonical = json.dumps(sorted(owners), separators=(',', ':')).encode()
    return {'format': 'cora-family-key-preflight-v1', 'status': 'passed',
            'physical_scenes': len(scenes), 'scene_views': len(views),
            'workers': len(specs), 'shared_calibration_pools': len(pools),
            'unique_planned_keys': len(owners),
            'planned_keys_sha256': hashlib.sha256(canonical).hexdigest(),
            'expected_methods': list(expected_methods),
            'predecision_freeze_verified': False, 'actual_execution_verified': False,
            'independence_verified': False, 'confirmatory_use_authorized': False,
            'scope': 'Declared keys only; shared keys within a scene and exact calibration reuse are intentional. '
                     'No proof of IID, complete provenance, chronology, physical assumptions or fairness.'}

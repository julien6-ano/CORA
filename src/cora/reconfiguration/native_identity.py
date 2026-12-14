"""Identity of the native planning problem, not a simulator safety proof.

Hashing these declared values detects mismatched catalogues, interventions,
costs and controller labels between a decision and its private reference. It
does not attest the simulator binary, random-scene distribution, numerical
semantics, or truth of the physical assumptions.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np


def native_execution_identity(adapter):
    """Describe and hash the ordered decision problem built by an adapter."""
    states = [[int(v) for v in state] for state in adapter.states]
    x = np.asarray(adapter.features, dtype=float)
    assignments = np.asarray(adapter.assignments)
    costs = np.asarray(adapter.costs, dtype=float)
    size = len(states)
    if (not size or len({tuple(s) for s in states}) != size or x.ndim != 2 or x.shape[0] != size
            or not np.isfinite(x).all() or assignments.ndim != 2 or assignments.shape[0] != size
            or assignments.dtype.kind not in 'iu' or costs.shape != (size,)
            or np.isnan(costs).any() or np.isneginf(costs).any() or np.any(costs < 0)):
        raise ValueError('Invalid native catalog, features, assignments or costs')
    baseline = adapter.baseline
    targets = tuple(adapter.targets)
    if (type(baseline) is not int or not 0 <= baseline < size or costs[baseline] != 0
            or not targets or any(type(t) is not int or not 0 <= t < size for t in targets)
            or len(set(targets)) != len(targets) or baseline not in targets
            or not np.isfinite(costs[list(targets)]).all()):
        raise ValueError('Invalid native baseline, targets or reachable costs')
    edges = []
    for edge in adapter.edges:
        if (type(edge.source) is not int or type(edge.target) is not int
                or not 0 <= edge.source < size or not 0 <= edge.target < size
                or not math.isfinite(float(edge.cost)) or edge.cost < 0):
            raise ValueError('Invalid native transition')
        edges.append([edge.source, edge.target, float(edge.cost)])
    if len({(e[0], e[1]) for e in edges}) != len(edges):
        raise ValueError('Duplicate native transition endpoints')
    edges.sort(key=lambda e: (e[0], e[1], e[2]))
    low, high, gamma = float(adapter.low), float(adapter.high), float(adapter.gamma)
    if not all(math.isfinite(v) for v in (low, high, gamma)) or low >= high or not 0 < gamma <= 1:
        raise ValueError('Invalid native normalization or discount')
    if (adapter.domain not in ('jaxnav', 'brasier') or type(adapter.seed) is not int or adapter.seed < 0
            or type(adapter.horizon) is not int or adapter.horizon < 1):
        raise ValueError('Invalid native domain, seed or horizon')
    profile = adapter.profile
    if not isinstance(profile, dict) or profile.get('domain') != adapter.domain:
        raise ValueError('Invalid native controller profile')
    controller = adapter.native.policy if adapter.domain == 'jaxnav' else adapter.policy
    controller_type = f'{type(controller).__module__}.{type(controller).__qualname__}'
    payload = {'format': 'cora-native-execution-identity-v1',
               'domain': adapter.domain, 'context': profile['context'],
               'controller_label': profile['controller'], 'controller_type': controller_type,
               'scene_seed': adapter.seed, 'horizon': adapter.horizon, 'gamma': gamma,
               'states': states, 'features': x.tolist(), 'assignments': assignments.tolist(),
               'organization_view': adapter.organization_view(), 'baseline': baseline,
               'targets': list(targets), 'normalized_costs': [float(v) if np.isfinite(v) else None for v in costs],
               'transitions': edges, 'return_range': [low, high]}
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return {'sha256': hashlib.sha256(encoded).hexdigest(), 'payload': payload,
            'scope': 'declared ordered planning problem; simulator binaries and distribution not independently verified'}


def validate_native_execution_identity(identity):
    """Check internal integrity of a recorded identity, not its provenance."""
    if not isinstance(identity, dict) or not isinstance(identity.get('payload'), dict):
        raise ValueError('A complete native execution identity is required')
    payload = identity['payload']
    if payload.get('format') != 'cora-native-execution-identity-v1':
        raise ValueError('Unknown native execution identity format')
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if identity.get('sha256') != hashlib.sha256(encoded).hexdigest():
        raise ValueError('Native execution identity digest mismatch')
    return identity['sha256']

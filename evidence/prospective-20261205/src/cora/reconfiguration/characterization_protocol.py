"""Public designs and a scientific execution gate for the physical follow-up.

Preparation and replay import no simulator. A HOLD cannot be bypassed by a CLI
flag. New physical observations require a reviewed new protocol version.
"""
from __future__ import annotations

from itertools import permutations, product
from pathlib import Path
import json
import re
import shutil

import numpy as np

from cora.constrained.features import BlockFeatures
from cora.server.storage import atomic_json, digest, identity, now
from cora.reconfiguration.box_reconstruction import affine_box_intervals
from cora.reconfiguration.identified_set import identified_intervals


def catalogue():
    local = tuple(permutations(range(3)))
    return [s for s in product(range(6), repeat=2)
            if sum(local[j][0] == 0 for j in s) >= 1
            and sum(local[j][0] == 2 for j in s) <= 1]


def ordered_pool(states, withheld):
    x = BlockFeatures((6, 6)).matrix(states)
    allowed = [i for i, s in enumerate(states) if tuple(s) not in {tuple(v) for v in withheld}]
    if 0 not in allowed:
        raise ValueError('The public design requires the observed status quo')
    pool = [0]; rank = np.linalg.matrix_rank(x[pool])
    for i in allowed:
        if i in pool:
            continue
        trial = np.linalg.matrix_rank(x[pool + [i]])
        if trial > rank:
            pool.append(i); rank = trial
    return x, pool + [i for i in allowed if i not in pool]


def scientific_gate(review, protocol):
    if review.get('physical_status') != 'pass':
        raise ValueError('HOLD_PHYSICAL: ' + review.get('reason', 'scientific priority has not passed'))
    if protocol.get('execution_status') != 'approved_new_version':
        raise ValueError('Use an explicitly approved NEW protocol version, not the held v1')
    if review.get('protocol_sha256') != identity(protocol):
        raise ValueError('Scientific review does not cover these protocol parameters')
    if not review.get('review_evidence'):
        raise ValueError('A review decision needs traceable scientific evidence')


def seed_audit(root, config):
    root, config = map(Path, (root, config))
    protocol = json.loads(config.read_text())
    requested = set()
    for first, last in protocol['seed_ranges'].values():
        stage = set(range(first, last + 1))
        if requested & stage:
            raise ValueError('Study seed ranges overlap')
        requested |= stage

    def intervals(value, active=False, range_context=False):
        result = []
        if isinstance(value, dict):
            first = next((value[k] for k in ('seed_first', 'first_seed', 'seed_start', 'start_seed') if k in value), None)
            last = next((value[k] for k in ('seed_last', 'last_seed', 'seed_end', 'end_seed') if k in value), None)
            if isinstance(first, int) and isinstance(last, int):
                result.append((first, last))
            for key, child in value.items():
                result += intervals(child, active or 'seed' in key.lower(), range_context or 'range' in key.lower())
        elif isinstance(value, list):
            if active and range_context and len(value) == 2 and all(type(v) is int for v in value):
                result.append(tuple(value))
            else:
                for child in value:
                    result += intervals(child, active, range_context)
        elif active and type(value) is int:
            result.append((value, value))
        return result

    conflicts = []
    for other in (root / 'configs').rglob('*.json'):
        if other.resolve() == config.resolve():
            continue
        for first, last in intervals(json.loads(other.read_text())):
            if any(first <= seed <= last for seed in requested):
                conflicts.append(str(other.relative_to(root)))
                break
    for path in (root / 'outputs').glob('**/seed_*'):
        match = re.fullmatch(r'seed_(\d+)(?:\.json)?', path.name)
        if match and int(match.group(1)) in requested:
            conflicts.append(str(path.relative_to(root)))
    for name in ('result.json', 'frozen_protocol.json', 'manifest.json'):
        for path in (root / 'outputs').rglob(name):
            for first, last in intervals(json.loads(path.read_text())):
                if any(first <= seed <= last for seed in requested):
                    conflicts.append(str(path.relative_to(root)))
                    break
    if conflicts:
        raise ValueError('Historical seed collision: ' + ', '.join(conflicts[:20]))
    return {'requested_count': len(requested), 'historical_collisions': 0}


def prepare(root, config, output):
    root, config, output = map(Path, (root, config, output))
    protocol = json.loads(config.read_text())
    seeds = seed_audit(root, config)
    review = json.loads((root / protocol['priority_review']).read_text())
    evidence = review.get('review_evidence', {})
    for label in ('priority', 'theory'):
        path = evidence.get(label + '_note')
        if path is None or digest(root / path) != evidence.get(label + '_sha256'):
            raise ValueError('Scientific review source changed: ' + label)
    states = catalogue()
    plans = {}
    for name, excluded in protocol['access'].items():
        features, order = ordered_pool(states, excluded)
        for count in protocol['prefixes'][name]:
            if count > len(order):
                raise ValueError('Declared prefix exceeds accessible organizations')
        plans[name] = {'order': order, 'accessible_count': len(order),
                       'prefixes': protocol['prefixes'][name],
                       'rank': int(np.linalg.matrix_rank(features[order]))}
    sources = [config, root / 'src/cora/reconfiguration/characterization_protocol.py',
               root / 'scripts/prepare_icaps_characterization.py',
               root / 'scripts/generate_icaps_conditioned_values.py',
               root / protocol['priority_review']]
    sources += sorted((root / 'src/cora').rglob('*.py'))
    sources += sorted((root / 'third_party/JaxMARL/jaxmarl').rglob('*.py'))
    source_hashes = {str(p.relative_to(root)): digest(p) for p in sorted(set(sources))}
    # Capture the actual old calibration receipt, without reading final values.
    calibration = root / protocol['bound_calibration_source']
    if protocol['bound_calibration_sha256'] != digest(calibration):
        raise ValueError('The frozen calibration receipt is missing or altered')
    record = {'format': 'cora-characterization-preparation-v1', 'protocol': protocol,
              'source_hashes': source_hashes, 'catalogue': states, 'designs': plans,
              'calibration_sha256': digest(calibration), 'seed_check': seeds,
              'physical_status': review['physical_status'], 'simulated_episodes': 0,
              'planned_final_episodes': len(states) * 30 * 2,
              'resource_scope': '64 new core-hours inclusive of pilot; 512 historical cap',
              'scientific_gate': review}
    fingerprint = identity(record)
    destination = output / 'prepared_protocol.json'
    if destination.exists():
        old = json.loads(destination.read_text())
        if old['fingerprint'] != fingerprint:
            raise ValueError('Preparation changed; choose a new immutable output version')
        for rel, expected in old['source_hashes'].items():
            if digest(output / 'sources' / rel) != expected:
                raise ValueError('Prepared source missing or altered')
        return old
    if output.exists() and any(output.iterdir()):
        raise ValueError('Refuse unknown nonempty preparation folder')
    output.mkdir(parents=True, exist_ok=True)
    for rel in source_hashes:
        dst = output / 'sources' / rel; dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / rel, dst)
    atomic_json(destination, {**record, 'fingerprint': fingerprint, 'prepared_utc': now()})
    return {**record, 'fingerprint': fingerprint}


def compare_observations(features, pool, means, costs, eta):
    """Selector boundary: receives observed values only, never the reference bank."""
    raw = np.asarray(pool)
    if (raw.ndim != 1 or not len(raw) or not np.issubdtype(raw.dtype, np.number)
            or not np.isfinite(raw).all() or np.any(raw != np.floor(raw))
            or len(set(raw.tolist())) != len(raw) or 0 not in raw):
        raise ValueError('Unique integer probes including the observed status quo required')
    pool = raw.astype(int); means = np.asarray(means, dtype=float)
    features = np.asarray(features, dtype=float)
    affine = affine_box_intervals(features, pool, means, np.zeros(len(pool)), costs,
                                  eta, strategy='optimal')
    conditioned = identified_intervals(features, pool, means, means, costs,
                                       structural_bound=eta, assumptions_established=False)
    base = int(np.flatnonzero(pool == 0)[0])
    rows = [{'target': int(i), 'lower': float(means[j] - means[base] - costs[i]),
             'upper': float(means[j] - means[base] - costs[i])} for j, i in enumerate(pool)]
    best = max(rows, key=lambda row: (row['lower'], -row['target']))
    results = {'affine_optimal_box': affine, 'conditioned_set': conditioned,
            'best_observed': {'status': 'feasible', 'intervals': rows,
                              'suggested_index': best['target'], 'adoption_authorized': False}}
    observed = features[pool]
    rank = int(np.linalg.matrix_rank(observed))
    identifiable = [i for i in range(len(features))
                    if np.linalg.matrix_rank(np.vstack((observed, features[i] - features[0]))) == rank]
    for result in results.values():
        result['algebraic_identifiable_targets'] = identifiable
    return results


def evaluate_intervals(result, truth, costs, pool):
    """Private evaluation, strictly after selector output is obtained."""
    truth = np.asarray(truth, dtype=float); costs = np.asarray(costs, dtype=float)
    gain = truth - truth[0] - costs
    usable = [r for r in result['intervals'] if r.get('lower') is not None and r.get('upper') is not None]
    untested = [r for r in usable if r['target'] not in pool]
    proposed = int(result.get('suggested_index', 0))
    return {'suggested_index': proposed, 'authorized_index': 0,
            'proposal_regret': float(np.max(gain) - gain[proposed]),
            'proposal_harmful': bool(gain[proposed] < -1e-8),
            'proposal_untested': proposed not in pool, 'proposal_abstained': proposed == 0,
            'finite_target_count': len(usable), 'total_target_count': len(truth),
            'finite_target_fraction': len(usable) / len(truth),
            'algebraic_identifiable_target_fraction': len(result.get('algebraic_identifiable_targets', [])) / len(truth),
            'covered_target_count': sum(r['lower'] - 1e-6 <= gain[r['target']] <= r['upper'] + 1e-6 for r in usable),
            # An infeasible model returns no intervals. It must not receive
            # vacuous 100% coverage in the physical study's primary metric.
            'all_finite_intervals_cover': bool(usable) and all(r['lower'] - 1e-6 <= gain[r['target']] <= r['upper'] + 1e-6 for r in usable),
            'covered_and_finite_fraction': sum(r['lower'] - 1e-6 <= gain[r['target']] <= r['upper'] + 1e-6 for r in usable) / len(truth),
            'mean_finite_untested_width': float(np.mean([r['upper'] - r['lower'] for r in untested])) if untested else None,
            'status': result['status'], 'intervals': result['intervals'],
            'bound_status': 'assumed; no physical authorization'}

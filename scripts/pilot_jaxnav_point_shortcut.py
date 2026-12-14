#!/usr/bin/env python3
"""Small post-hoc comparison of the current LP and point-contrast shortcut.

This benchmarks only compatible-set projection on archived JaxNav probes.
It neither measures data collection/calibration nor evaluates new scenes.
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
from itertools import permutations
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy

import cora.reconfiguration.identified_set as identified_module
from cora.reconfiguration.identified_set import identified_intervals
from cora.reconfiguration.prospective_jaxnav import swap_paths

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'outputs/external-baseline-jaxnav-v2-20261205/external-analysis.json'
PROTOCOL = ROOT / 'configs/external_baseline_jaxnav_v2_protocol.json'
SEAL = ROOT / 'configs/external_baseline_jaxnav_v2_seal.json'
PINNED = {
    REPORT: 'f521fbe802db5e370978d2013fe4cbe122d4b786335453340231ee2f033751a9',
    PROTOCOL: '85e2979bc96c7d18bf621d6f3b213a70ac0acb4ae3876d137ab414aa79c6a37e',
    SEAL: '454a43dd1093aaeab3ab180fa24074cd4f98902546b9c2a75ce0ab5f33195cd4',
}
SOURCES = tuple(ROOT / 'src/cora/reconfiguration' / name for name in
                ('identified_set.py', 'prospective_jaxnav.py', 'paths.py'))
CONTEXTS = ('isolated', 'shared')
REPEATS = 3


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def compare(full, fast, expected, tolerance=1e-8):
    """Check every reported target interval and the selected target."""
    if (full['status'] != fast['status'] or full['status'] != expected['status']
            or full['suggested_index'] != fast['suggested_index']
            or full['suggested_index'] != expected['selected']
            or full['unsupported_targets'] != fast['unsupported_targets']):
        raise ValueError('Different status, support or selection')
    guard_fields = ('selected_index', 'adopted', 'adoption_authorized',
                    'conditional_certificate', 'formal_arithmetic_verified',
                    'status_certified', 'intervals_certified', 'regret_upper_bound')
    if any(full[k] != fast[k] for k in guard_fields):
        raise ValueError('Different decision or certification guard')
    x, y = full['diagnostic_regret_estimate'], fast['diagnostic_regret_estimate']
    if (x is None) != (y is None) or (x is not None and abs(x-y) > tolerance):
        raise ValueError('Different diagnostic regret')
    a, b = full['intervals'], fast['intervals']
    if len(a) != len(b):
        raise ValueError('Different target counts')
    diffs = []
    for left, right in zip(a, b):
        if left['target'] != right['target'] or left['status'] != right['status']:
            raise ValueError('Different target order or status')
        for side in ('lower', 'upper'):
            x, y = left[side], right[side]
            if x is None or y is None:
                if x is not y:
                    raise ValueError('Different unsupported bound')
            elif not math.isfinite(x) or not math.isfinite(y) or abs(x-y) > tolerance:
                raise ValueError('Different finite interval')
            else:
                diffs.append(abs(x-y))
    return max(diffs, default=0.)


def timed(kwargs, shortcut):
    wall0, cpu0 = time.perf_counter_ns(), time.process_time_ns()
    result = identified_intervals(**kwargs, analytic_observed=shortcut)
    return result, {'wall_seconds': (time.perf_counter_ns()-wall0)/1e9,
                    'cpu_seconds': (time.process_time_ns()-cpu0)/1e9}


def counted(kwargs, shortcut):
    """Count HiGHS invocations outside the measured repetitions."""
    original = identified_module.linprog
    calls = []
    def wrapped(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    with patch.object(identified_module, 'linprog', wrapped):
        result = identified_intervals(**kwargs, analytic_observed=shortcut)
    return result, len(calls)


def reference_costs(states):
    """Independent BFS on the archived within-triad transposition graph."""
    states = [tuple(s) for s in states]
    if len(set(states)) != len(states) or (0, 0) not in states:
        raise ValueError('Invalid state catalogue')
    local = list(permutations(range(3)))
    dist = {states.index((0, 0)): 0}
    queue = deque(dist)
    while queue:
        i = queue.popleft()
        for j, candidate in enumerate(states):
            changed = [b for b in range(2) if states[i][b] != candidate[b]]
            if len(changed) != 1:
                continue
            b = changed[0]
            if sum(x != y for x, y in zip(local[states[i][b]], local[candidate[b]])) != 2:
                continue
            if j not in dist:
                dist[j] = dist[i] + 1
                queue.append(j)
    if len(dist) != len(states):
        raise ValueError('Disconnected state catalogue')
    return [dist[i] * .01 for i in range(len(states))]


def cpu_model():
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    dest = args.output.resolve()
    if not dest.is_relative_to(ROOT/'experiments') or dest.exists():
        raise ValueError('Output must be a new path below experiments/')
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
        if os.environ.get(name) != '1':
            raise ValueError(f'{name}=1 required before Python starts')
    for path, digest in PINNED.items():
        if sha(path) != digest:
            raise ValueError(f'Archived input differs: {path.name}')
    source_before = {path.name: sha(path) for path in SOURCES}
    script_before = sha(Path(__file__))
    seal = json.loads(SEAL.read_text())
    if seal['protocol_sha256'] != PINNED[PROTOCOL]:
        raise ValueError('Seal and protocol disagree')
    protocol, report = json.loads(PROTOCOL.read_text()), json.loads(REPORT.read_text())
    if report['seal_sha256'] != PINNED[SEAL] or report['failures']:
        raise ValueError('Unexpected report status')
    seeds = seal['assessment_seeds'][:2]
    if len(seeds) != 2 or len(set(seeds)) != 2:
        raise ValueError('Expected two distinct scene seeds')
    units, failures = [], []
    load_before = os.getloadavg() if hasattr(os, 'getloadavg') else None
    for context in CONTEXTS:
        plan = protocol['plans'][f'jaxnav/{context}/restricted']
        rows = {r['seed']: r for r in report['records'][context+'/restricted_12']}
        for scene_index, seed in enumerate(seeds):
            row = {'context': context, 'seed': seed, 'repetitions': []}
            try:
                archived = rows[seed]
                queries = archived['methods']['cora']['queries']
                expected_indices = [i for i, count in enumerate(plan['plan']['decision']) for _ in range(count)]
                if (len(queries) != 12 or [q['step'] for q in queries] != list(range(12))
                        or [q['index'] for q in queries] != expected_indices
                        or len({q['index'] for q in queries}) != 12):
                    raise ValueError('Archived probes differ from the fixed decision plan')
                e = [q['index'] for q in queries]
                y = [q['value'] for q in queries]
                costs = swap_paths(plan['states'])['costs']
                if not np.allclose(costs, reference_costs(plan['states']), atol=1e-12, rtol=0):
                    raise ValueError('Current path costs differ from independent BFS')
                kwargs = dict(features=plan['features'], experiments=e, observation_lower=y,
                              observation_upper=y, costs=costs,
                              baseline=plan['baseline'], targets=plan['targets'],
                              structural_bound=plan['eta'])
                expected = {'selected': archived['methods']['cora']['selected'],
                            'status': archived['cora_status']}
                full, full_calls = counted(kwargs, False)
                fast, fast_calls = counted(kwargs, True)
                compare(full, fast, expected)
                if full_calls - fast_calls != 2 * fast['observed_point_shortcuts']:
                    raise ValueError('Unexpected solver-call savings')
                row['warmup_solver_calls'] = {'full': full_calls, 'shortcut': fast_calls}
                for rep in range(REPEATS):
                    order = ('full', 'shortcut') if (rep+scene_index)%2 == 0 else ('shortcut', 'full')
                    results, durations = {}, {}
                    for method in order:
                        results[method], durations[method] = timed(kwargs, method == 'shortcut')
                    difference = compare(results['full'], results['shortcut'], expected)
                    count = results['shortcut']['observed_point_shortcuts']
                    if count != len(set(e) & set(plan['targets'])) - 1:
                        raise ValueError('Unexpected point-contrast count')
                    row['repetitions'].append({'order': list(order), 'timings': durations,
                                               'max_absolute_bound_difference': difference,
                                               'shortcuts': count})
                row['selection'] = full['suggested_index']
                row['status'] = full['status']
                row['archived_selection_matches'] = True
            except Exception as exc:
                failures.append({'context': context, 'seed': seed, 'exception': type(exc).__name__,
                                 'message': str(exc)})
            units.append(row)
    if ({path.name: sha(path) for path in SOURCES} != source_before
            or sha(Path(__file__)) != script_before):
        failures.append({'exception': 'SourceChanged', 'message': 'Code changed during measurement'})
    summary = {}
    if not failures:
        for context in CONTEXTS:
            context_units = [u for u in units if u['context'] == context]
            pairs = []
            for unit in context_units:
                ms = {m: statistics.median(r['timings'][m]['wall_seconds'] for r in unit['repetitions'])
                      for m in ('full', 'shortcut')}
                pairs.append(ms | {'ratio_full_over_shortcut': ms['full']/ms['shortcut']})
            summary[context] = {'scenes': len(context_units),
                'median_full_seconds': statistics.median(v['full'] for v in pairs),
                'median_shortcut_seconds': statistics.median(v['shortcut'] for v in pairs),
                'ratio_range': [min(v['ratio_full_over_shortcut'] for v in pairs),
                                max(v['ratio_full_over_shortcut'] for v in pairs)]}
    result = {'scope': 'post-hoc local projection-only pilot; not end-to-end or confirmatory',
              'fingerprints': {'report': PINNED[REPORT], 'protocol': PINNED[PROTOCOL],
                               'seal': PINNED[SEAL], 'controlled_sources': source_before, 'script': script_before},
              'protocol': {'scene_rule': 'first two sealed assessment seeds', 'contexts': CONTEXTS,
                           'same_seeds_across_contexts': True, 'warmups_per_method_and_scene': 1,
                           'repetitions_per_method_and_scene': REPEATS, 'order': 'alternating',
                           'observations': 'archived in-memory decision probes only'},
              'system': {'python': sys.version, 'platform': platform.platform(), 'numpy': np.__version__,
                         'scipy': scipy.__version__, 'cpu_model': cpu_model(),
                         'affinity_cpus': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
                         'load_average_before': load_before,
                         'load_average_after': os.getloadavg() if hasattr(os, 'getloadavg') else None,
                         'threads': {n: os.environ.get(n) for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS')}},
              'units': units, 'failures': failures, 'summary': summary,
              'limitations': ['Two scenes per context, same seeds across contexts; repetitions are not new scenes',
                              'Current code, not the sealed historical source; only archived selections are checked',
                              'Only projection is timed; acquisition, paths, calibration, references and controls are excluded',
                              'Host scheduling is uncontrolled; solver outcomes can differ near numerical tolerance',
                              'Feasibility and all bounds are floating-point diagnostics, not formal certificates',
                              'Only projection, path-cost and pilot sources are hashed; other dependencies have versions only',
                              'Hashes establish consistency with local records, not independent provenance or chronology']}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps({'failures': failures, 'summary': summary}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

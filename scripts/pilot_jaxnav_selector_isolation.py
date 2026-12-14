#!/usr/bin/env python3
"""Small post-hoc CPU timing pilot using archived JaxNav query traces.

CORA's historical selector was run in a bundle with four controls. Here a
clock inserted at the return of its unchanged identified-intervals routine
captures the original run_fixed prefix before those controls run. This is not
an end-to-end timing or a guarantee about real data collection.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True  # Never write bytecode into the archived snapshot.

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import statistics
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'outputs/external-baseline-jaxnav-v2-20261205/external-analysis.json'
SEAL = ROOT / 'configs/external_baseline_jaxnav_v2_seal.json'
PROTOCOL = ROOT / 'configs/external_baseline_jaxnav_v2_protocol.json'
SNAPSHOT = ROOT / 'outputs/external-baseline-jaxnav-v2-20261205/replay-inputs/jaxnav-1133972397/jaxnav_raw/sources'
REPORT_SHA = 'f521fbe802db5e370978d2013fe4cbe122d4b786335453340231ee2f033751a9'
SEAL_SHA = '454a43dd1093aaeab3ab180fa24074cd4f98902546b9c2a75ce0ab5f33195cd4'
PROTOCOL_SHA = '85e2979bc96c7d18bf621d6f3b213a70ac0acb4ae3876d137ab414aa79c6a37e'
METHODS = ('cora', 'capped_rage', 'alieva_single_phase')
CONTEXTS = ('isolated', 'shared')
REPEATS = 3


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_inputs():
    for path, digest in ((REPORT, REPORT_SHA), (SEAL, SEAL_SHA), (PROTOCOL, PROTOCOL_SHA)):
        if sha(path) != digest:
            raise ValueError(f'Archived input differs: {path.name}')
    seal = json.loads(SEAL.read_text())
    if seal['protocol_sha256'] != PROTOCOL_SHA:
        raise ValueError('Seal and protocol disagree')
    source_hashes = {}
    for group in ('source_hashes', 'comparison_sources_sha256'):
        for name, digest in seal[group].items():
            if not name.startswith('src/cora/'):
                continue
            path = SNAPSHOT / name
            if path.is_symlink() or not path.is_file() or sha(path) != digest:
                raise ValueError(f'Archived source differs: {name}')
            source_hashes[name] = digest
    if not source_hashes:
        raise ValueError('No frozen CORA sources')
    return seal, source_hashes


def observer_from_trace(expected):
    """Strictly replay only the method's own previously recorded queries."""
    seen = []
    def observe(index, step):
        if step != len(seen) or step >= len(expected):
            raise ValueError('Unexpected query order or count')
        item = expected[step]
        if item['step'] != step or item['index'] != index:
            raise ValueError('Method requested a different archived observation')
        seen.append({'index': index, 'step': step, 'value': item['value']})
        return item['value']
    return observe, seen


def validate_shared_observations(archived):
    """Check the deterministic return agrees across overlapping query sets."""
    values = {}
    for method in METHODS:
        queries = archived[method]['queries']
        if len(queries) != 12:
            raise ValueError('Historical query budget differs')
        for step, query in enumerate(queries):
            if (query['step'] != step or type(query['index']) is not int
                    or not math.isfinite(query['value'])):
                raise ValueError('Invalid archived query')
            index, value = query['index'], query['value']
            if index in values and values[index] != value:
                raise ValueError('Shared query has inconsistent return')
            values[index] = value


def timed_cora_prefix(implementation, plan, eta, observe):
    """Clock the unchanged run_fixed through return of identified_intervals.

    run_fixed continues after the clock stops so its result and query log can
    be checked. The other controls run but their work is not in this duration.
    This prefix excludes the final extraction of the returned target and adds
    a Python clock wrapper; neither overhead is measured separately.
    """
    original = implementation.identified_intervals
    captured = []
    def wrapped(*args, **kwargs):
        result = original(*args, **kwargs)
        captured.append((time.perf_counter_ns(), time.process_time_ns()))
        return result
    with patch.object(implementation, 'identified_intervals', wrapped):
        wall = time.perf_counter_ns()
        cpu = time.process_time_ns()
        result = implementation.run_fixed(plan, eta, observe)
        full_wall = time.perf_counter_ns()
        full_cpu = time.process_time_ns()
    if len(captured) != 1:
        raise ValueError('Expected exactly one identified-intervals call')
    end_wall, end_cpu = captured[0]
    return result, {'wall_seconds': (end_wall - wall) / 1e9,
                    'cpu_seconds': (end_cpu - cpu) / 1e9,
                    'bundle_wall_seconds': (full_wall - wall) / 1e9,
                    'bundle_cpu_seconds': (full_cpu - cpu) / 1e9}


def timed_bandit(function, plan, observe):
    wall = time.perf_counter_ns()
    cpu = time.process_time_ns()
    result = function(plan, observe)
    end_wall, end_cpu = time.perf_counter_ns(), time.process_time_ns()
    return result, {'wall_seconds': (end_wall - wall) / 1e9,
                    'cpu_seconds': (end_cpu - cpu) / 1e9}


def one_method(implementation, method, plan, eta, archived, cora_status=None):
    observe, seen = observer_from_trace(archived['queries'])
    if method == 'cora':
        result, duration = timed_cora_prefix(implementation, plan, eta, observe)
        selected = result['cora']
    else:
        functions = {'capped_rage': implementation.run_capped_rage,
                     'alieva_single_phase': implementation.run_alieva_single_phase}
        result, duration = timed_bandit(functions[method], plan, observe)
        selected = result['selected']
    if (selected != archived['selected'] or seen != archived['queries']
            or result['queries'] != archived['queries']):
        raise ValueError(f'{method}: selection or query trace differs from archive')
    if method == 'cora' and cora_status is not None and result['cora_status'] != cora_status:
        raise ValueError('CORA status differs from archive')
    if any(v <= 0 for v in duration.values()):
        raise ValueError('Invalid timing')
    return {'selected': selected, 'query_count': len(seen), **duration}


def summarize(units):
    out = {}
    for context in CONTEXTS:
        group = [u for u in units if u['context'] == context]
        if not group or len({u['seed'] for u in group}) != len(group):
            raise ValueError('Missing or duplicated scenes')
        methods = {}
        for method in METHODS:
            wall = [statistics.median(rep['measurements'][method]['wall_seconds']
                                      for rep in u['repetitions']) for u in group]
            cpu = [statistics.median(rep['measurements'][method]['cpu_seconds']
                                     for rep in u['repetitions']) for u in group]
            methods[method] = {'median_of_scene_medians_wall_seconds': statistics.median(wall),
                               'scene_medians_wall_range_seconds': [min(wall), max(wall)],
                               'scene_medians_cpu_range_seconds': [min(cpu), max(cpu)]}
        out[context] = {'scenes': len(group), 'methods': methods}
    return out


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
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / 'experiments') or output.exists():
        raise ValueError('Output must be a new path below experiments/')
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
        if os.environ.get(name) != '1':
            raise ValueError(f'{name}=1 required before Python starts')
    seal, source_hashes = verify_inputs()
    # Make the sealed snapshot the only provider of CORA modules.
    sys.path.insert(0, str(SNAPSHOT / 'src'))
    import numpy as np
    import scipy
    from cora.reconfiguration import external_jaxnav_comparison as implementation
    from cora.reconfiguration.prospective_jaxnav import swap_paths
    protocol = json.loads(PROTOCOL.read_text())
    report = json.loads(REPORT.read_text())
    if report['seal_sha256'] != SEAL_SHA or report['failures']:
        raise ValueError('Historical report has failures or a different seal')
    seeds = seal['assessment_seeds'][:2]
    if len(seeds) != 2 or len(set(seeds)) != 2:
        raise ValueError('Expected two distinct scenes')
    units, failures = [], []
    load_before = os.getloadavg() if hasattr(os, 'getloadavg') else None
    for context in CONTEXTS:
        old = protocol['plans'][f'jaxnav/{context}/restricted']
        plan = {key: old[key] for key in ('features', 'accessible', 'targets', 'baseline')}
        plan['counts'] = old['plan']['decision']
        plan['costs'] = swap_paths(old['states'])['costs']
        records = {row['seed']: row for row in report['records'][context + '/restricted_12']}
        for scene_index, seed in enumerate(seeds):
            archived = records[seed]['methods']
            validate_shared_observations(archived)
            cora_status = records[seed]['cora_status']
            row = {'context': context, 'seed': seed, 'repetitions': []}
            try:
                # The same warm-up and all three orders are used per unit.
                for method in METHODS:
                    one_method(implementation, method, plan, old['eta'], archived[method], cora_status)
                for repeat in range(REPEATS):
                    offset = (repeat + scene_index) % len(METHODS)
                    order = list(METHODS[offset:] + METHODS[:offset])
                    observations = {method: one_method(implementation, method, plan, old['eta'], archived[method], cora_status)
                                    for method in order}
                    row['repetitions'].append({'order': order, 'measurements': observations})
            except Exception as exc:
                failures.append({'context': context, 'seed': seed, 'exception': type(exc).__name__,
                                 'message': str(exc)})
            units.append(row)
    loaded = {}
    for name, module in list(sys.modules.items()):
        if name != 'cora' and not name.startswith('cora.'):
            continue
        file = getattr(module, '__file__', None)
        if file is None:
            continue
        path = Path(file).resolve()
        if not path.is_relative_to(SNAPSHOT):
            raise ValueError(f'Non-frozen CORA module was imported: {name}')
        relative = path.relative_to(SNAPSHOT).as_posix()
        if relative not in source_hashes or sha(path) != source_hashes[relative]:
            raise ValueError(f'Loaded source not in seal: {relative}')
        loaded[relative] = source_hashes[relative]
    summary = summarize(units) if not failures else None
    result = {
        'scope': 'post-hoc local exploratory timing; not a full-resource comparison',
        'fingerprints': {'report': REPORT_SHA, 'seal': SEAL_SHA, 'protocol': PROTOCOL_SHA,
                         'pilot_script': sha(Path(__file__)), 'loaded_cora_sources': loaded},
        'protocol': {'scene_rule': 'first two assessment seeds in the archived seal',
                     'contexts': list(CONTEXTS), 'same_scene_seeds_across_contexts': True,
                     'warmups_per_method_and_scene': 1, 'measured_repetitions_per_method_and_scene': REPEATS,
                     'method_order': 'cyclic permutations, shifted by scene',
                     'query_budget_per_method': 12, 'observer': 'each method receives only its archived queries'},
        'system': {'python': sys.version, 'platform': platform.platform(), 'cpu_model': cpu_model(),
                   'affinity_cpus': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
                   'load_average_before': load_before,
                   'load_average_after': os.getloadavg() if hasattr(os, 'getloadavg') else None,
                   'numpy': np.__version__, 'scipy': scipy.__version__,
                   'environment': {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
                   'max_rss_kib_process_after_pilot': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
        'units': units, 'failures': failures, 'summary': summary,
        'limitations': ['Two historical scenes per context, not independent confirmatory evaluation',
                        'Repeated runs reuse exactly the same observations and are not new scenes',
                        'CORA time is its historical run_fixed prefix through identified_intervals return; '
                        'a Python clock wrapper adds overhead and final result extraction is excluded',
                        'The four controls still run after the CORA clock stops and may affect later caches',
                        'RAGE and Alieva timings cover their complete adapted selector calls',
                        'Imports, process initialization, warm-ups and plan preparation are outside the timed calls',
                        'Methods run sequentially; host workload and CPU scheduling are not controlled',
                        'All selectors use in-memory observations; query sets differ across methods',
                        'Data collection, design, training, calibration, oracle, installation, and physical execution are excluded',
                        'A shared process peak RSS cannot be attributed to an individual selector',
                        'Pinned inputs establish integrity against local seals, not historical provenance or chronology']}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({'failures': failures, 'summary': summary}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

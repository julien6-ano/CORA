"""Short, bounded comparison of exact star selection and streaming enumeration.

This microbenchmark uses synthetic rational inputs; it collects no simulator
data and reports no operational guarantee. A per-measurement deadline bounds
the enumerator. Preparation and calibration are outside both timed sections.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
from itertools import product
import json
import math
import os
import platform
from pathlib import Path
import random
from fractions import Fraction
import statistics
import sys
import time
import tracemalloc

import numpy

from cora.reconfiguration.factorial_star import factorial_star_plan


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ('scripts/benchmark_factorial_star.py',
           'src/cora/reconfiguration/factorial_star.py',
           'src/cora/reconfiguration/exact_affine_witness.py')


class DeadlineExceeded(Exception):
    pass


def make_case(groups, seed):
    """Use small fixed-bit rational inputs; one alternative per group."""
    if not isinstance(groups, int) or isinstance(groups, bool) or groups < 1:
        raise ValueError('groups must be a positive integer')
    random_source = random.Random(seed)
    return {
        'baseline': Fraction(1, 2),
        'baseline_radius': Fraction(1, 100),
        'observations': [[Fraction(random_source.randrange(30, 95), 100)]
                         for _ in range(groups)],
        'radii': [[Fraction(random_source.randrange(0, 4), 100)]
                  for _ in range(groups)],
        'costs': [[Fraction(random_source.randrange(0, 5), 100)]
                  for _ in range(groups)],
        'eta': Fraction(1, 100),
    }


def exhaustive_lower(case, deadline):
    """Enumerate all binary organizations without materializing the catalogue.

    The reconstruction is the unique star contrast. This baseline does not
    solve a separate LP per target, deliberately avoiding artificial overhead.
    The timed work includes each target's contrast, noise and model bounds.
    """
    groups = len(case['observations'])
    best = Fraction(0)
    for state in product((0, 1), repeat=groups):
        if time.perf_counter() >= deadline:
            raise DeadlineExceeded
        changed = sum(state)
        if not changed:
            continue
        center = -changed * case['baseline']
        noise = changed * case['baseline_radius']
        total_cost = Fraction(0)
        for g, value in enumerate(state):
            if value:
                center += case['observations'][g][0]
                noise += case['radii'][g][0]
                total_cost += case['costs'][g][0]
        model = 0 if changed == 1 else 2 * changed * case['eta']
        lower = center - noise - total_cost - model
        if lower > best:
            best = lower
    return best


def optimized_lower(case, deadline):
    if time.perf_counter() >= deadline:
        raise DeadlineExceeded
    result = factorial_star_plan(**case)
    if time.perf_counter() >= deadline:
        raise DeadlineExceeded
    return Fraction(result['conditional_lower_bound'])


def measure(method, case, cap_seconds, memory):
    gc.collect()
    if memory:
        tracemalloc.start()
    start = time.perf_counter()
    try:
        value = method(case, start + cap_seconds)
        elapsed = time.perf_counter() - start
        peak = tracemalloc.get_traced_memory()[1] if memory else None
        return {'status': 'complete', 'value': str(value),
                'wall_seconds': elapsed, 'peak_python_bytes': peak}
    except DeadlineExceeded:
        elapsed = time.perf_counter() - start
        peak = tracemalloc.get_traced_memory()[1] if memory else None
        return {'status': 'deadline', 'value': None, 'wall_seconds': elapsed,
                'peak_python_bytes': peak}
    finally:
        if memory:
            tracemalloc.stop()


def cpu_description():
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return None


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def benchmark(groups_list, seed, cap_seconds, repetitions):
    if (isinstance(cap_seconds, bool) or not isinstance(cap_seconds, (int, float))
            or not math.isfinite(cap_seconds) or cap_seconds <= 0 or cap_seconds > 2
            or type(repetitions) is not int or repetitions < 1 or repetitions > 5):
        raise ValueError('cap or repetitions exceed the short-run limits')
    if not groups_list or any(type(g) is not int or not 1 <= g <= 20 for g in groups_list):
        raise ValueError('groups must lie in [1, 20]')
    rows = []
    for groups in groups_list:
        case_seed = seed + groups
        case = make_case(groups, case_seed)
        raw = {'optimized': [], 'enumerated': []}
        for repetition in range(repetitions):
            # Reverse order each time to limit a systematic first-run effect.
            order = [('optimized', optimized_lower), ('enumerated', exhaustive_lower)]
            if repetition % 2:
                order.reverse()
            for name, method in order:
                raw[name].append(measure(method, case, cap_seconds, memory=False))
        memory = {name: measure(method, case, cap_seconds, memory=True)
                  for name, method in [('optimized', optimized_lower), ('enumerated', exhaustive_lower)]}
        completed = [item['value'] for entries in raw.values() for item in entries
                     if item['status'] == 'complete']
        completed.extend(item['value'] for item in memory.values() if item['status'] == 'complete')
        if len(set(completed)) > 1:
            raise AssertionError('exact optima disagree')
        all_done = all(item['status'] == 'complete' for entries in raw.values() for item in entries)
        all_done = all_done and all(item['status'] == 'complete' for item in memory.values())
        medians = {name: statistics.median(item['wall_seconds'] for item in entries)
                   if all(item['status'] == 'complete' for item in entries) else None
                   for name, entries in raw.items()}
        rows.append({'groups': groups, 'probe_count': groups + 1, 'implicit_catalogue': 2**groups,
                     'seed': case_seed, 'timing_runs': raw, 'median_wall_seconds': medians,
                     'memory_runs': memory, 'all_complete_and_equal': all_done})
    return {'status': 'complete' if all(row['all_complete_and_equal'] for row in rows) else 'partial',
            'python': sys.version, 'python_executable': sys.executable,
            'numpy': numpy.__version__, 'platform': platform.platform(),
            'processor': cpu_description(), 'seed': seed, 'repetitions': repetitions,
            'thread_variables': {key: os.environ.get(key) for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')},
            'per_measurement_cap_seconds': cap_seconds, 'results': rows,
            'source_sha256': {path: sha(ROOT / path) for path in SOURCES},
            'caveats': ['synthetic, binary, fully factorized inputs only',
                        'same input and exact rational box bound; ties may select different targets',
                        'enumeration is streaming and does not solve per-target LPs',
                        'deadline is checked on every enumerated target and adds measured overhead',
                        'input preparation, observations, calibration, graph construction and execution are excluded',
                        'Python traced peak allocation is not RSS, native memory or total memory',
                        'timings and memory use depend on hardware, load, runtime and input bit lengths',
                        'not a JaxNav or BRASIER result and not an end-to-end comparison']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('pilot', 'benchmark'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Refusing to overwrite an existing report')
    groups = (3, 5, 7) if args.stage == 'pilot' else (8, 10, 12, 14)
    report = benchmark(groups, seed=20261212, cap_seconds=2.0, repetitions=3)
    report['stage'] = args.stage
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(args.output)


if __name__ == '__main__':
    main()

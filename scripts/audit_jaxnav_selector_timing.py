"""Audit archived JaxNav selector timings and query overlap, not total costs.

The fixed selector is timed as a bundle containing CORA and four controls.
Times are not isolated per algorithm or comparable end-to-end budgets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'outputs/external-baseline-jaxnav-v2-20261205/external-analysis.json'
SEAL = ROOT / 'configs/external_baseline_jaxnav_v2_seal.json'
REPORT_SHA256 = 'f521fbe802db5e370978d2013fe4cbe122d4b786335453340231ee2f033751a9'
SEAL_SHA256 = '454a43dd1093aaeab3ab180fa24074cd4f98902546b9c2a75ce0ab5f33195cd4'
SOURCE_PATHS = ('scripts/analyze_external_baseline_jaxnav.py',
                'src/cora/reconfiguration/external_jaxnav_comparison.py')
FIXED = ('cora', 'best_observed', 'point_estimate', 'status_quo', 'same_data_ols')
TIMED = ('capped_rage', 'alieva_single_phase')
CONTEXTS = ('isolated', 'shared')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def query_indices(entry):
    queries = entry['queries']
    if len(queries) != 12:
        raise ValueError('unexpected query count')
    indices = []
    for step, query in enumerate(queries):
        if (query['step'] != step or type(query['index']) is not int
                or not 0 <= query['index'] < 20
                or not math.isfinite(query['value'])):
            raise ValueError('invalid query')
        indices.append(query['index'])
    return indices


def describe(values):
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError('invalid recorded duration')
    return {'n': len(values), 'mean_seconds': float(np.mean(values)),
            'median_seconds': float(np.median(values)),
            'p05_seconds': float(np.quantile(values, .05)),
            'p95_seconds': float(np.quantile(values, .95))}


def analyze(data, expected_seeds):
    if data['failures'] or set(expected_seeds) != set(CONTEXTS):
        raise ValueError('failures or missing contexts')
    out = {}
    for context in CONTEXTS:
        rows = data['records'][context + '/restricted_12']
        if len(rows) != len(expected_seeds[context]):
            raise ValueError('unexpected scene count')
        observed, durations, overlap = set(), {'fixed_bundle': [], **{m: [] for m in TIMED}}, []
        for row in rows:
            seed = row['seed']
            if seed in observed or seed not in expected_seeds[context]:
                raise ValueError('duplicate or unexpected scene')
            observed.add(seed)
            methods = row['methods']
            fixed_time = methods['cora']['duration_seconds']
            queries = methods['cora']['queries']
            if any(methods[m]['duration_seconds'] != fixed_time or methods[m]['queries'] != queries
                   for m in FIXED):
                raise ValueError('fixed controls do not share timing and queries')
            durations['fixed_bundle'].append(fixed_time)
            for name in TIMED:
                durations[name].append(methods[name]['duration_seconds'])
            selected = {name: set(query_indices(methods[name])) for name in ('cora',) + TIMED}
            recorded_values = {}
            for name in ('cora',) + TIMED:
                for query in methods[name]['queries']:
                    index, value = query['index'], query['value']
                    if index in recorded_values and recorded_values[index] != value:
                        raise ValueError('shared query has inconsistent return')
                    recorded_values[index] = value
            overlap.append({'cora_distinct': len(selected['cora']),
                            'rage_distinct': len(selected['capped_rage']),
                            'alieva_distinct': len(selected['alieva_single_phase']),
                            'cora_rage_shared': len(selected['cora'] & selected['capped_rage']),
                            'cora_alieva_shared': len(selected['cora'] & selected['alieva_single_phase']),
                            'all_three_union': len(set.union(*selected.values()))})
        keys = overlap[0].keys()
        out[context] = {'n_scenes': len(rows),
                        'timings': {name: describe(values) for name, values in durations.items()},
                        'distinct_query_count_ranges': {key: [min(x[key] for x in overlap),
                                                               max(x[key] for x in overlap)] for key in keys}}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or any(output.is_relative_to((ROOT / x).resolve()) for x in ('outputs', 'imports', 'third_party')):
        raise ValueError('refusing existing or archived output')
    if sha256(REPORT) != REPORT_SHA256 or sha256(SEAL) != SEAL_SHA256:
        raise ValueError('input fingerprint mismatch')
    seal = json.loads(SEAL.read_text())
    for path in SOURCE_PATHS:
        if sha256(ROOT / path) != seal['comparison_sources_sha256'][path]:
            raise ValueError('source does not match frozen analysis')
    data = json.loads(REPORT.read_text())
    if data['seal_sha256'] != SEAL_SHA256:
        raise ValueError('analysis and seal disagree')
    seeds = set(seal['assessment_seeds'])
    result = {'scope': 'descriptive archived selector timings and query overlap only',
              'analysis_sha256': REPORT_SHA256, 'seal_sha256': SEAL_SHA256,
              'audit_script_sha256': sha256(Path(__file__)),
              'contexts': analyze(data, {ctx: seeds for ctx in CONTEXTS}),
              'limitations': ['fixed time covers CORA and four controls; each receives the same value',
                              'bandit times cover their respective individual selectors',
                              'selectors query an in-memory deterministic catalogue; no collection time',
                              'preparation, calibration, oracle, orchestration, hardware and memory are not matched',
                              'timings are descriptive and source hashes do not independently attest provenance',
                              'query unions describe possible reuse only, not a prospective pooled design']}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

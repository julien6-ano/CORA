#!/usr/bin/env python3
"""Post-hoc JaxNav sensitivity to a common, fixed grid of eta multipliers.

Uses archived final deterministic-scene outcomes; no noise is introduced.
Run with PYTHONPATH pointing to the archived frozen-source/src.
"""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import copy
import hashlib
import json
from datetime import datetime, timezone

import numpy as np
from cora.reconfiguration.prospective import select, evaluate

ROOT = Path(__file__).resolve().parents[1]
MONITOR = ROOT/'outputs/prospective_grid5000/final-20261205-monitor'
MULTIPLIERS = (0., .5, 1., 2.)
SELECT_ARGS = ('features', 'experiments', 'means', 'radii', 'costs', 'structural_bound', 'baseline', 'targets')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def task(item):
    path, multiplier = item
    scene = json.loads(Path(path).read_text())
    if scene['domain'] != 'jaxnav' or any(scene['radii']):
        raise ValueError('Expected deterministic JaxNav observations')
    # The public view contains neither reference means nor reference radii.
    view = copy.deepcopy({k: v for k, v in scene.items() if k != 'reference_means'})
    view['metadata'].pop('reference_radii', None)
    view['metadata'].pop('native_recorded_costs', None)
    view['structural_bound'] *= multiplier
    chosen = select(*(view[k] for k in SELECT_ARGS))
    scoring = copy.deepcopy(view)
    scoring['reference_means'] = scene['reference_means']
    scoring['metadata']['reference_radii'] = scene['metadata']['reference_radii']
    result = evaluate(scoring, chosen)
    return {'context': result['context'], 'access': result['access'], 'scene_seed': result['scene_seed'],
            'eta_factor': multiplier, 'eta': view['structural_bound'], 'methods': chosen['methods'],
            'model_status': result['C2']['model_status'],
            'point_coverage': result['C2']['point_simultaneous_coverage_finite'],
            'coverage_class': result['C2']['simultaneous_coverage_class'],
            'mean_width': result['C1']['mean_finite_width'],
            'cora': result['C3']['cora'], 'best_observed': result['C3']['best_observed']}


def mean_ci(values, seed):
    x = np.asarray(values, dtype=float)
    if len(x) < 20 or np.ptp(x) == 0:
        return {'mean': float(x.mean()), 'ci95': None, 'n': int(len(x))}
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(5000, len(x)), replace=True).mean(axis=1)
    return {'mean': float(x.mean()), 'ci95': [float(v) for v in np.quantile(means, [.025,.975])], 'n': int(len(x))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    status = json.loads((MONITOR/'status.json').read_text())
    if status['status'] != 'complete' or any(v['outcome'] != 'verified' for v in status['shards'].values()):
        raise SystemExit('All nine campaign shards must have been verified.')
    paths = sorted(ROOT.glob('outputs/prospective_grid5000/cora-prospective-final-20261205-s*/remote/output/jaxnav/*/*/*/scene.json'))
    if len(paths) != 344:
        raise SystemExit(f'Expected 344 scene/access files; found {len(paths)}')
    if args.output.exists():
        raise SystemExit('Refusing to overwrite an existing analysis directory.')
    args.output.mkdir(parents=True)
    # Record the exploratory grid before launching any of its recalculations.
    protocol = {'status': 'post-hoc exploratory; fixed before recalculation, not preregistered',
        'fixed_utc': datetime.now(timezone.utc).isoformat(), 'eta_multipliers': MULTIPLIERS,
        'noise': 'all archived zero radii unchanged', 'cases': len(paths),
        'scene_hashes_sha256': {str(p.relative_to(ROOT)): digest(p) for p in paths},
        'script_sha256': digest(__file__), 'merged_manifest_sha256': digest(MONITOR/'merged/manifest.json'),
        'limitations': ['H3 is assumed even for the unchanged multiplier; smaller eta need not bound residuals.',
            'Unadjusted bootstrap intervals are exploratory; this post-hoc grid is not a family of confirmatory tests.',
            'Values are exact only for the recorded deterministic scenarios, not for unobserved stochastic deployments.',
            'Atomic installation does not validate physical execution of transitions.']}
    (args.output/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    original = {}
    for p in paths:
        rec = json.loads(p.with_name('result.json').read_text())
        e = rec['evaluation']
        key = (e['context'], e['access'], e['scene_seed'])
        if key in original:
            raise ValueError('Duplicate scene identity')
        original[key] = rec['selection']['methods']
    rows = []
    jobs = [(str(p), multiplier) for p in paths for multiplier in MULTIPLIERS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, row in enumerate(pool.map(task, jobs, chunksize=4), 1):
            rows.append(row)
            if index % 100 == 0:
                print(f'{index}/{len(jobs)} analyses', flush=True)
    for r in rows:
        if r['eta_factor'] == 1 and r['methods'] != original[r['context'],r['access'],r['scene_seed']]:
            raise ValueError('Baseline is not reproducible from archived selection')
    groups = defaultdict(list)
    for r in rows:
        groups[(r['context'],r['access'],r['eta_factor'])].append(r)
    summary = []
    for key, group in sorted(groups.items()):
        diffs = [r['cora']['regret_reference_point']-r['best_observed']['regret_reference_point'] for r in group]
        summary.append({'context': key[0], 'access': key[1], 'eta_factor': key[2], 'eta':group[0]['eta'],
            'n': len(group), 'model_status': dict(Counter(r['model_status'] for r in group)),
            'point_simultaneous_coverage': sum(r['point_coverage'] for r in group),
            'coverage_class': dict(Counter(r['coverage_class'] for r in group)),
            'mean_finite_width': float(np.mean([r['mean_width'] for r in group])),
            'cora_abstentions': sum(r['cora']['abstained'] for r in group),
            'cora_selects_untested': sum(r['cora']['selected_untested'] for r in group),
            'cora_harmful': sum(r['cora']['harmful_reference_point'] for r in group),
            'paired_regret_cora_minus_best_observed': mean_ci(diffs, 9261)})
    for name,value in [('results.json',rows),('summary.json',summary)]:
        (args.output/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    (args.output/'completed.json').write_text(json.dumps({'status':'complete', 'analysis_count': len(rows),
        'baseline_decisions_reproduced':len(original), 'protocol_sha256': digest(args.output/'protocol.json'),
        'results_sha256': digest(args.output/'results.json'), 'summary_sha256': digest(args.output/'summary.json')}, indent=2)+'\n')
    print(f'Complete: {len(rows)} analyses; {args.output}', flush=True)


if __name__ == '__main__':
    main()

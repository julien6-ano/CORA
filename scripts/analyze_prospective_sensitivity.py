#!/usr/bin/env python3
"""Post-hoc BRASIER sensitivity analysis, with no simulator reruns.

Uses the frozen pilot-based secondary calibration, alters either eta or the
observation radii, and reruns the frozen selector on public observations only.
This analysis is exploratory and cannot establish H3 or H4. Run with
PYTHONPATH pointing to the archived frozen-source/src, not the current tree.
"""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import copy
import hashlib
import json
import os
import sys

import numpy as np
from cora.reconfiguration.prospective import select, evaluate
from cora.reconfiguration.prospective_calibrated import calibrated_view

ROOT = Path(__file__).resolve().parents[1]
MONITOR = ROOT / 'outputs/prospective_grid5000/final-20261205-monitor'
VARIANTS = ((0., 1.), (.5, 1.), (1., 1.), (2., 1.), (1., .25), (1., .5), (1., 2.))
KEYS = ('features', 'experiments', 'means', 'radii', 'costs', 'structural_bound', 'baseline', 'targets')


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def task(item):
    path, calibration, eta_factor, radius_factor = item
    scene = json.loads(Path(path).read_text())
    view = calibrated_view(scene, calibration)
    view['structural_bound'] *= eta_factor
    view['radii'] = [radius_factor * x for x in view['radii']]
    chosen = select(*(view[k] for k in KEYS))
    scoring = copy.deepcopy(view)
    scoring['reference_means'] = scene['reference_means']
    scoring['metadata']['reference_radii'] = scene['metadata']['reference_radii']
    result = evaluate(scoring, chosen)
    return {'domain': 'brasier', 'context': result['context'], 'access': result['access'],
            'scene_seed': result['scene_seed'], 'eta_factor': eta_factor, 'radius_factor': radius_factor,
            'eta': view['structural_bound'], 'radius': view['radii'][0],
            'model_status': result['C2']['model_status'],
            'point_coverage': result['C2']['point_simultaneous_coverage_finite'],
            'coverage_class': result['C2']['simultaneous_coverage_class'],
            'mean_width': result['C1']['mean_finite_width'],
            'cora': result['C3']['cora'], 'best_observed': result['C3']['best_observed'],
            'methods': chosen['methods']}


def mean_ci(values, seed):
    x = np.asarray(values, dtype=float)
    if len(x) < 20 or np.ptp(x) == 0:
        return {'mean': float(x.mean()), 'ci95': None, 'n': int(len(x))}
    rng = np.random.default_rng(seed)
    samples = rng.choice(x, size=(5000, len(x)), replace=True).mean(axis=1)
    return {'mean': float(x.mean()), 'ci95': [float(v) for v in np.quantile(samples, [.025, .975])], 'n': int(len(x))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    config = json.loads((ROOT / 'configs/prospective_final_v1.json').read_text())
    calibration = config['secondary_calibration']
    status = json.loads((MONITOR / 'status.json').read_text())
    if status['status'] != 'complete' or any(v['outcome'] != 'verified' for v in status['shards'].values()):
        raise SystemExit('All nine campaign shards must have been verified.')
    paths = sorted(ROOT.glob('outputs/prospective_grid5000/cora-prospective-final-20261205-s*/remote/output/brasier/*/*/*/scene.json'))
    if len(paths) != 344:
        raise SystemExit(f'Expected 344 scene/access files; found {len(paths)}')
    if args.output.exists():
        raise SystemExit('Refusing to overwrite an existing analysis directory.')
    args.output.mkdir(parents=True)
    jobs = [(str(p), calibration, e, r) for p in paths for e, r in VARIANTS]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, row in enumerate(pool.map(task, jobs, chunksize=4), 1):
            rows.append(row)
            if index % 100 == 0:
                print(f'{index}/{len(jobs)} analyses', flush=True)
    original = json.loads((MONITOR / 'merged/calibrated_results.json').read_text())
    old = {(r['evaluation']['context'], r['evaluation']['access'], r['evaluation']['scene_seed']): r['selection']['methods'] for r in original}
    for r in rows:
        if r['eta_factor'] == 1 and r['radius_factor'] == 1:
            if r['methods'] != old[(r['context'], r['access'], r['scene_seed'])]:
                raise ValueError('Baseline is not reproducible from archived calibrated selection')
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r['context'], r['access'], r['eta_factor'], r['radius_factor'])].append(r)
    summary = []
    for key, group in sorted(grouped.items()):
        differences = [r['cora']['regret_reference_point']-r['best_observed']['regret_reference_point'] for r in group]
        summary.append({'context': key[0], 'access': key[1], 'eta_factor': key[2], 'radius_factor': key[3],
            'n': len(group), 'eta': group[0]['eta'], 'radius': group[0]['radius'],
            'model_status': dict(Counter(r['model_status'] for r in group)),
            'point_simultaneous_coverage': sum(r['point_coverage'] for r in group),
            'reference_coverage_classes': dict(Counter(r['coverage_class'] for r in group)),
            'mean_finite_width': float(np.mean([r['mean_width'] for r in group])),
            'cora_abstentions': sum(r['cora']['abstained'] for r in group),
            'cora_selects_untested': sum(r['cora']['selected_untested'] for r in group),
            'cora_harmful_reference_point': sum(r['cora']['harmful_reference_point'] for r in group),
            'cora_harm_reference_classes': dict(Counter(r['cora'].get('harmful_reference_class','unavailable') for r in group)),
            'paired_regret_cora_minus_best_observed': mean_ci(differences, 5124)})
    provenance = {'status': 'exploratory post hoc, not preregistered, not a deployment certificate',
       'limits': ['Changed radii need not satisfy the stochastic-noise assumption H4.',
                  'No multiplier establishes the structural-bound assumption H3.',
                  'Point coverage uses a finite independent Monte Carlo reference and is not truth.',
                  'Bootstrap intervals are descriptive, unadjusted for multiple comparisons, and do not propagate reference uncertainty.',
                  'Eta and radius sensitivity modifies declared assumptions, not underlying physical interaction or actual sample budget.'],
       'reference': 'The selection receives no independent reference values; these are read only after selection.',
       'variants': VARIANTS, 'scenes': len(paths), 'scene_hashes_sha256': {str(p.relative_to(ROOT)): digest(p) for p in paths},
       'config_sha256': digest(ROOT/'configs/prospective_final_v1.json'), 'script_sha256': digest(Path(__file__)),
       'merged_manifest_sha256': digest(MONITOR/'merged/manifest.json'),
       'python': sys.version, 'numpy': np.__version__, 'calibrated_baseline_decisions_exactly_reproduced': True}
    for name, value in [('results.json', rows), ('summary.json', summary), ('provenance.json', provenance)]:
        (args.output/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    print(f'Complete: {len(rows)} analyses; {args.output}', flush=True)


if __name__ == '__main__':
    main()

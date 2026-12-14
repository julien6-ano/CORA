#!/usr/bin/env python3
"""Post-hoc sensitivity of controlled CORA decisions to a false noise proxy.

Run against the sealed campaign source via PYTHONPATH.  The 100 archived valid
worlds are reanalysed; 100 new exactly additive worlds use disjoint seeds.
The grid, seeds and code hashes are written before outcomes are computed.
The selector receives public inputs only.  No physical safety claim is made.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import cora.reconfiguration.prospective as prospective
import cora.reconfiguration.prospective_controlled as controlled
from cora.reconfiguration.prospective import select, evaluate

ROOT = Path(__file__).resolve().parents[1]
MONITOR = ROOT / 'outputs/prospective_grid5000/final-20261205-monitor'
FROZEN = MONITOR / 'frozen-source'
MERGED = MONITOR / 'merged'
FACTORS = (0., .25, .5, 1.)
NEW_SEEDS = tuple(range(997001, 997101))
KEYS = ('features', 'experiments', 'means', 'radii', 'costs', 'structural_bound', 'baseline', 'targets')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def additive_world(seed):
    # Use the established generator's fixed design, beta and Gaussian draws;
    # remove its independently generated residual before building observations.
    scene = controlled.controlled_scene(seed, 'valid')
    x = np.asarray(scene['features'], float)
    beta = np.asarray(scene['metadata']['beta'], float)
    truth = x @ beta
    noise = np.asarray(scene['metadata']['noise_samples'], float)
    scene['context'] = 'exact_additive_noise_sensitivity'
    scene['reference_means'] = truth.tolist()
    scene['means'] = (truth[scene['experiments']] + noise.mean(axis=1)).tolist()
    scene['structural_bound'] = 0.
    scene['metadata']['actual_max_residual'] = 0.
    scene['metadata']['actual_residual'] = np.zeros(len(truth)).tolist()
    scene['metadata']['reference_role'] = 'known exact synthetic additive truth'
    scene['assumptions']['H3'] = 'established by construction: exact additivity, eta zero'
    if np.max(np.abs(truth - x @ beta)) != 0:
        raise ValueError('Additive construction invalid')
    return scene


def task(job):
    arm, scene, factor = job
    inputs = {k: scene[k] for k in KEYS}
    inputs['radii'] = [float(factor * r) for r in scene['radii']]
    # These are the only arguments the selector can consume: no truth or noise.
    chosen = select(*(inputs[k] for k in KEYS))
    scoring = dict(scene)
    scoring['radii'] = inputs['radii']
    scoring['assumptions'] = dict(scene['assumptions'])
    if factor < 1:
        scoring['assumptions']['H4'] = 'deliberately false Gaussian sigma proxy; true sigma remains unchanged'
    result = evaluate(scoring, chosen)
    noise = np.asarray(scene['metadata']['noise_samples'], float)
    event = bool(np.all(np.abs(noise.mean(axis=1)) <= np.asarray(inputs['radii']) + 1e-14))
    return {'arm': arm, 'scene_seed': scene['scene_seed'], 'radius_factor': factor,
            'eta': scene['structural_bound'], 'radius': inputs['radii'][0],
            'true_noise_sigma': scene['metadata']['noise_sigma'], 'box_event_holds': event,
            'selection': chosen, 'evaluation': result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        raise SystemExit('workers must be positive')
    for module, name in ((prospective, 'prospective.py'), (controlled, 'prospective_controlled.py')):
        if Path(module.__file__).resolve() != (FROZEN/'src/cora/reconfiguration'/name).resolve():
            raise SystemExit('Run with PYTHONPATH pointing to the archived frozen-source/src')
    manifest_path = MERGED/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    source_path = MERGED/'controlled_results.json'
    if manifest['status'] != 'complete' or digest(source_path) != manifest['artifact_sha256']['controlled_results.json']:
        raise ValueError('Controlled results failed merged campaign seal')
    # Verify the full frozen scientific source tree against the campaign seal.
    for name, expected in manifest['source_sha256'].items():
        if name.startswith('src/cora/') and digest(FROZEN/name) != expected:
            raise ValueError('Frozen scientific source changed: ' + name)
    original = json.loads(source_path.read_text())
    valid = [item for item in original if item['scene']['context'] == 'valid']
    if len(original) != 200 or len(valid) != 100 or len({r['scene']['scene_seed'] for r in valid}) != 100:
        raise ValueError('Expected 100 distinct archived valid and 100 stress scenes')
    if set(NEW_SEEDS) & {r['scene']['scene_seed'] for r in original}:
        raise ValueError('New additive seeds overlap the archived controlled worlds')
    for item in valid:
        s = item['scene']
        if s['metadata']['actual_max_residual'] > s['structural_bound'] + 1e-12:
            raise ValueError('Archived valid world violates its structural construction')
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {'status': 'post-hoc exploratory; not a deployment certificate',
        'fixed_utc_before_calculations': datetime.now(timezone.utc).isoformat(),
        'noise_radius_factors': FACTORS, 'archived_valid_scenes': 100,
        'new_additive_scenes': 100, 'new_additive_seeds': NEW_SEEDS,
        'construction': 'new exactly additive truth X beta, same fixed design and known Gaussian sigma=0.1 with n=16',
        'design': 'same observations and truth within each arm across all factors; eta fixed within arm',
        'noise_interpretation': 'factor<1 falsely assumes Gaussian sigma times factor; true noise distribution unchanged',
        'selection_boundary': 'select receives public features, observed means, assumed radii, costs and eta only; evaluate sees truth afterwards',
        'input_sha256': digest(source_path), 'merged_manifest_sha256': digest(manifest_path),
        'script_sha256': digest(Path(__file__)), 'python': sys.version, 'numpy': np.__version__,
        'frozen_science_files_verified': sum(k.startswith('src/cora/') for k in manifest['source_sha256']),
        'limits': ['post hoc and exploratory; no multiplicity-adjusted inference',
                   'finite synthetic worlds, not simulator or real deployment safety',
                   'reducing a bound does not change the actual observational noise',
                   'H3 and H4 are mathematical constructions here, not established on native environments']}
    write(args.output/'protocol.json', protocol)
    try:
        additive = [additive_world(seed) for seed in NEW_SEEDS]
        write(args.output/'additive_scenes.json', additive)
        jobs = [(arm, scene, factor) for arm, scenes in
                [('archived_bounded_residual', [item['scene'] for item in valid]), ('new_exact_additive', additive)]
                for scene in scenes for factor in FACTORS]
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            rows = list(executor.map(task, jobs, chunksize=4))
        if len(rows) != 800 or len({(r['arm'],r['scene_seed'],r['radius_factor']) for r in rows}) != 800:
            raise ValueError('Missing or duplicated result')
        baseline = {item['scene']['scene_seed']: item['selection']['methods'] for item in valid}
        for row in rows:
            if row['arm'] == 'archived_bounded_residual' and row['radius_factor'] == 1:
                if row['selection']['methods'] != baseline[row['scene_seed']]:
                    raise ValueError('Archived original decisions did not reproduce')
        # Perturb truth only after selection; the resulting decision must stay fixed.
        first = additive[0]
        before = select(*(first[k] for k in KEYS))
        altered = dict(first); altered['reference_means'] = [v+1 if i else v for i,v in enumerate(first['reference_means'])]
        after = select(*(altered[k] for k in KEYS))
        if before['methods'] != after['methods'] or evaluate(first,before)['C2'] == evaluate(altered,after)['C2']:
            raise ValueError('Selection/evaluation separation check failed')
        groups = defaultdict(list)
        for row in rows:
            groups[(row['arm'], row['radius_factor'])].append(row)
        summary = []
        for (arm, factor), group in sorted(groups.items()):
            c2 = [r['evaluation']['C2'] for r in group]
            c3 = [r['evaluation']['C3']['cora'] for r in group]
            statuses = Counter(x['model_status'] for x in c2)
            rejected = [r for r in group if r['selection']['model_status'] in ('inconsistent_model','numerical_failure')]
            summary.append({'arm':arm, 'radius_factor':factor, 'n':len(group), 'eta':group[0]['eta'],
                'radius':group[0]['radius'], 'box_event_holds':sum(r['box_event_holds'] for r in group),
                'simultaneous_true_coverage':sum(x['point_simultaneous_coverage_finite'] for x in c2),
                'target_coverage_mean':float(np.mean([x['point_coverage_fraction_of_all_targets'] for x in c2])),
                'model_status_counts':dict(statuses), 'model_rejections':len(rejected),
                'rejections_abstaining':sum(r['evaluation']['C3']['cora']['abstained'] for r in rejected),
                'cora_abstentions':sum(x['abstained'] for x in c3),
                'cora_selects_untested':sum(x['selected_untested'] for x in c3),
                'cora_harmful_true_gain':sum(x['harmful_reference_point'] for x in c3),
                'mean_finite_width':float(np.mean([r['evaluation']['C1']['mean_finite_width'] for r in group]))})
        write(args.output/'results.json', rows)
        write(args.output/'summary.json', summary)
        write(args.output/'completion.json', {'status':'complete', 'analyses':len(rows),
              'original_decisions_factor_one_reproduced':100, 'truth_perturbation_boundary_check':'passed',
              'artifacts_sha256':{p.name:digest(p) for p in sorted(args.output.iterdir()) if p.is_file()}})
        print(json.dumps(summary, indent=2), flush=True)
    except BaseException as exc:
        write(args.output/'failure.json', {'status':'failed_preserved', 'error':repr(exc)})
        raise


if __name__ == '__main__':
    main()

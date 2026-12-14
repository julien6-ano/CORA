#!/usr/bin/env python3
"""Post-hoc comparison of paired and unpaired H3 score calibration.

Previously inspected BRASIER scenes: descriptive exploration, not a fresh
evaluation. No outcome is supplied to any selector or used to select a plan.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from cora.reconfiguration.marginal_h3 import calibrate_scene_scores, classify_test_score, minimax_residual_bounds
from cora.reconfiguration.paired_h3 import paired_minimax_residual_bounds


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(Path('configs/prospective_final_v1.json').read_text())
    seeds = np.asarray(cfg['scene_seeds'], dtype=np.int64)
    if len(seeds) != 86 or len(set(seeds)) != 86:
        raise ValueError('Expected 86 distinct scene seeds')
    split = np.random.default_rng(86439109).permutation(seeds)
    calids, testids = split[:68].tolist(), split[68:].tolist()
    contexts = ('forecast_day', 'open_season')
    methods = ('unpaired_hoeffding', 'unpaired_support_hoeffding', 'paired_hoeffding', 'paired_bernstein')
    prefixes = (16, 32, 64)
    files = {}
    for path in map(Path, glob.glob('outputs/prospective_grid5000/cora-prospective-final-*/remote/output/brasier/*/*/full/scene.json')):
        scene = json.loads(path.read_text())
        key = scene['context'], int(scene['scene_seed'])
        if key in files:
            raise ValueError(f'Duplicate scene: {key}')
        files[key] = path
    if set(files) != {(c, int(seed)) for c in contexts for seed in seeds}:
        raise ValueError('Incomplete archived BRASIER reference set')
    sources = ['scripts/analyze_paired_h3_archive.py', 'src/cora/reconfiguration/marginal_h3.py',
               'src/cora/reconfiguration/paired_h3.py', 'src/cora/reconfiguration/paired_concentration.py',
               'configs/prospective_final_v1.json']
    protocol = {'status': 'post-hoc exploration on previously inspected data, not preregistered or confirmatory',
                'split_seed': 86439109, 'calibration_ids': calids, 'test_ids': testids,
                'contexts': contexts, 'methods': methods, 'prefixes': prefixes,
                'alpha_conformal_per_context': .0225,
                'calibration_reference_delta_per_context': .005 / 4,
                'test_reference_delta_per_context': .005 / 4,
                'multiplicity': 'Budget per fixed method and prefix matches prior 4-group study. No simultaneous guarantee over three prefixes or four methods or selection between them.',
                'bounds': 'Unpaired Hoeffding per organization, with and without the universal support cap, vs paired Hoeffding or Bernstein per difference, all with union bound over scenes and targets within context.',
                'assumptions': 'iid bounded [0,1] episode columns conditional on scene, shared columns across all organizations; exchangeable scene scores; fixed family and n; floating-point LP tolerance.',
                'source_sha256': {p: sha(Path(p)) for p in sources}}
    (args.output / 'protocol.json').write_text(json.dumps(protocol, indent=2, allow_nan=False) + '\n')
    rows = []
    signatures = {}
    for context in contexts:
        for seed in seeds:
            path = files[context, int(seed)]
            scene = json.loads(path.read_text())
            bank_path = path.parent / 'raw_banks.npz'
            bank_sha = sha(bank_path)
            if bank_sha != scene['metadata']['raw_banks_sha256']:
                raise ValueError(f'Raw bank hash mismatch: {path}')
            sig = json.dumps({'features': scene['features'], 'states': scene['states']}, sort_keys=True)
            if context in signatures and signatures[context] != sig:
                raise ValueError('Features or catalogue change inside a context')
            signatures[context] = sig
            features = np.asarray(scene['features'], float)
            means = np.asarray(scene['reference_means'], float)
            with np.load(bank_path) as bank:
                ids = bank['reference_indices']
                values = bank['reference_normalized_return']
                if not np.array_equal(ids, np.arange(len(means))) or values.shape != (len(means), 64):
                    raise ValueError('Incomplete reference bank')
                if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)) or not np.allclose(values.mean(axis=1), means):
                    raise ValueError('Invalid reference values')
                partition = 'calibration' if int(seed) in calids else 'test'
                scene_count = len(calids) if partition == 'calibration' else len(testids)
                delta = (.005 / 4) / scene_count
                for n in prefixes:
                    z = values[:, :n]
                    radius = math.sqrt(math.log(2 * len(means) / delta) / (2 * n))
                    unpaired = minimax_residual_bounds(features, z.mean(axis=1), np.full(len(means), radius))
                    support_upper = min(unpaired['upper'], .5 + unpaired['numerical_tolerance'])
                    bounds = {'unpaired_hoeffding': unpaired, 'unpaired_support_hoeffding': {**unpaired, 'upper': support_upper}}
                    for method in ('hoeffding', 'bernstein'):
                        bounds['paired_' + method] = paired_minimax_residual_bounds(features, z, int(scene['baseline']), delta, method)
                    rows.append({'context': context, 'seed': int(seed), 'partition': partition, 'prefix': n,
                                 'scene_sha256': sha(path), 'bank_sha256': bank_sha, 'unpaired_reference_radius': radius,
                                 'bounds': bounds})
    summary = {}
    for context in contexts:
        summary[context] = {}
        for prefix in prefixes:
            summary[context][str(prefix)] = {}
            group = [r for r in rows if r['context'] == context and r['prefix'] == prefix]
            for method in methods:
                cal = [r for r in group if r['partition'] == 'calibration']
                test = [r for r in group if r['partition'] == 'test']
                obj = calibrate_scene_scores([str(r['seed']) for r in cal], [r['bounds'][method]['upper'] for r in cal], .0225)
                classes = [classify_test_score(obj, str(r['seed']), r['bounds'][method]) for r in test]
                summary[context][str(prefix)][method] = {
                    'threshold': obj.threshold, 'rank': obj.rank,
                    'calibration_upper_median': float(np.median([r['bounds'][method]['upper'] for r in cal])),
                    'calibration_point_median': float(np.median([r['bounds'][method]['point'] for r in cal])),
                    'test_counts': {s: classes.count(s) for s in ('covered', 'violation', 'uncertain')},
                }
    result = {'summary': summary, 'records': rows}
    (args.output / 'results.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Post-hoc fixed-bet H3 diagnostics on previously inspected BRASIER banks.

This analysis never simulates or supplies a reference to a selector.  It uses
the archived 68/18 split and one fixed 64-episode prefix.  Its method and bet
were explored after seeing related data, so it is not a prospective test.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
from pathlib import Path
import platform

import numpy as np
import scipy

from cora.reconfiguration.fixed_bet_h3 import fixed_bet_h3_bounds
from cora.reconfiguration.marginal_h3 import calibrate_scene_scores, classify_test_score, minimax_residual_bounds


ROOT = Path(__file__).resolve().parents[1]
CONTEXTS = ('forecast_day', 'open_season')
METHODS = ('unpaired_support_hoeffding', 'paired_fixed_bet')
SPLIT_SEED = 86439109
PREFIX = 64
BET = .99
ALPHA_RANK = .0225
ALPHA_REFERENCES_PER_CONTEXT = .005 / 4


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize(rows, calibration_ids, test_ids, alpha=ALPHA_RANK):
    """Use calibration rows only for thresholds; classify disjoint test rows."""
    calids, heldids = tuple(map(str, calibration_ids)), tuple(map(str, test_ids))
    if not calids or not heldids or len(set(calids)) != len(calids) or len(set(heldids)) != len(heldids):
        raise ValueError('unique nonempty calibration and test ids required')
    if set(calids) & set(heldids):
        raise ValueError('calibration and test ids must be disjoint')
    indexed = {str(r['seed']): r for r in rows}
    if len(indexed) != len(rows) or set(indexed) != set(calids) | set(heldids):
        raise ValueError('rows must exactly match the declared split')
    result = {}
    for method in METHODS:
        calibration = calibrate_scene_scores(calids, [indexed[i]['bounds'][method]['upper'] for i in calids], alpha)
        classes = [classify_test_score(calibration, i, indexed[i]['bounds'][method]) for i in heldids]
        result[method] = {
            'rank': calibration.rank,
            'threshold': calibration.threshold,
            'calibration_upper_median': float(np.median([indexed[i]['bounds'][method]['upper'] for i in calids])),
            'test_counts': {s: classes.count(s) for s in ('covered', 'violation', 'uncertain')},
        }
    return result


def _scene(path, context, seed, delta):
    scene = json.loads(path.read_text())
    if scene['context'] != context or int(scene['scene_seed']) != seed:
        raise ValueError('scene does not match declared key')
    bank_path = path.parent / 'raw_banks.npz'
    if sha(bank_path) != scene['metadata']['raw_banks_sha256']:
        raise ValueError('raw bank hash mismatch')
    with np.load(bank_path) as bank:
        z = np.asarray(bank['reference_normalized_return'], float)
        ids = np.asarray(bank['reference_indices'])
    features = np.asarray(scene['features'], float)
    means = np.asarray(scene['reference_means'], float)
    if (z.shape != (36, PREFIX) or features.shape[0] != 36 or not np.array_equal(ids, np.arange(36))
            or not np.isfinite(z).all() or np.any((z < 0) | (z > 1))
            or not np.allclose(z.mean(axis=1), means, rtol=0., atol=1e-10)):
        raise ValueError('incomplete or inconsistent paired catalog bank')
    radius = math.sqrt(math.log(2 * len(z) / delta) / (2 * PREFIX))
    unpaired = minimax_residual_bounds(features, z.mean(axis=1), np.full(len(z), radius))
    unpaired['upper'] = min(unpaired['upper'], .5 + unpaired['numerical_tolerance'])
    betting = fixed_bet_h3_bounds(features, z, int(scene['baseline']), delta, BET)
    return {'context': context, 'seed': seed, 'scene_sha256': sha(path), 'bank_sha256': sha(bank_path),
            'feature_signature': hashlib.sha256(json.dumps(
                {'features': scene['features'], 'states': scene['states']}, sort_keys=True).encode()).hexdigest(),
            'reference_delta_per_scene_and_method': delta, 'unpaired_radius': radius,
            'bounds': {METHODS[0]: unpaired, METHODS[1]: betting}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    destination = args.output.resolve()
    if any(destination.is_relative_to(ROOT / p) for p in ('outputs', 'imports')):
        raise ValueError('output cannot be placed in protected evidence directories')
    if destination.exists():
        raise FileExistsError(destination)
    cfg = json.loads((ROOT / 'configs/prospective_final_v1.json').read_text())
    seeds = np.asarray(cfg['scene_seeds'], dtype=np.int64)
    if len(seeds) != 86 or len(set(seeds)) != 86:
        raise ValueError('Expected 86 distinct scene seeds')
    split = np.random.default_rng(SPLIT_SEED).permutation(seeds)
    calids, testids = split[:68].tolist(), split[68:].tolist()
    files = {}
    pattern = str(ROOT / 'outputs/prospective_grid5000/cora-prospective-final-*/remote/output/brasier/*/*/full/scene.json')
    for path in map(Path, glob.glob(pattern)):
        scene = json.loads(path.read_text())
        key = scene['context'], int(scene['scene_seed'])
        if key in files:
            raise ValueError(f'duplicate scene {key}')
        files[key] = path
    if set(files) != {(c, int(seed)) for c in CONTEXTS for seed in seeds}:
        raise ValueError('incomplete archived BRASIER reference set')

    records, summary = [], {}
    for context in CONTEXTS:
        scene_records = []
        # Two methods share the per-context reference failure budget.
        for partition, ids in (('calibration', calids), ('test', testids)):
            delta = ALPHA_REFERENCES_PER_CONTEXT / len(METHODS) / len(ids)
            for seed in ids:
                row = _scene(files[context, int(seed)], context, int(seed), delta)
                row['partition'] = partition
                scene_records.append(row)
        if len({r['feature_signature'] for r in scene_records}) != 1:
            raise ValueError('catalog or features change inside a context')
        summary[context] = summarize(scene_records, calids, testids)
        records.extend(scene_records)
    sources = ('scripts/analyze_fixed_bet_h3_archive.py', 'src/cora/reconfiguration/fixed_bet_h3.py',
               'src/cora/reconfiguration/marginal_h3.py', 'configs/prospective_final_v1.json')
    report = {
        'status': 'complete',
        'scope': ('post-hoc exploration on previously inspected scenes; no physical simulation or deployment; '
                  'the method and bet were selected after exploratory inspection'),
        'methods': METHODS, 'prefix': PREFIX, 'fixed_bet': BET, 'split_seed': SPLIT_SEED,
        'calibration_ids': calids, 'test_ids': testids,
        'alpha_conformal_per_context': ALPHA_RANK,
        'alpha_reference_per_context_and_partition': ALPHA_REFERENCES_PER_CONTEXT,
        'alpha_allocation': ('per context and calibration/test partition, split reference risk equally '
                             'between methods, then across scenes, then across contrasts and two tails'),
        'limitations': ('exchangeability and conditional mean/support are assumptions; no simultaneous '
                        'guarantee over post-hoc method/bet choices; LP and bisection arithmetic unverified; '
                        'references used for scoring, never for a deployment selector; '
                        'calibration costs full archived catalogs; no end-to-end budget or decision result'),
        'conditional_deployment_authorized': False,
        'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__},
        'sources': {p: sha(ROOT / p) for p in sources},
        'summary': summary, 'records': records,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

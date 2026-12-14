#!/usr/bin/env python3
"""Post-hoc diagnostics, no selector or final confirmation; print to stdout."""
from __future__ import annotations

import glob
import hashlib
import json
from pathlib import Path

import numpy as np

from cora.reconfiguration.cycle_h3 import paired_cycle_h3_upper
from cora.reconfiguration.fixed_bet_h3 import fixed_bet_h3_bounds
from cora.reconfiguration.marginal_h3 import calibrate_scene_scores

ROOT = Path(__file__).resolve().parents[1]
PREFIX = 64
BET = .99
RANK_ALPHA = .0225
# Each method considered individually; this is not a family-wise comparison.
FUTURE_SCORE_DELTA = .00125


def main():
    cfg = json.loads((ROOT / 'configs/prospective_final_v1.json').read_text())
    seeds = np.random.default_rng(86439109).permutation(cfg['scene_seeds'])[:68]
    files = {}
    pattern = str(ROOT / 'outputs/prospective_grid5000/cora-prospective-final-*/remote/output/brasier/*/*/full/scene.json')
    for path in map(Path, glob.glob(pattern)):
        scene = json.loads(path.read_text())
        key = scene['context'], int(scene['scene_seed'])
        if key in files:
            raise ValueError(f'Duplicate scene: {key}')
        files[key] = path
    report = {}
    for context in ('forecast_day', 'open_season'):
        scores = {'cycle_envelope': [], 'pair_baseline': []}
        hashes = []
        for seed in seeds:
            path = files[context, int(seed)]
            scene = json.loads(path.read_text())
            bank = path.parent / 'raw_banks.npz'
            if hashlib.sha256(bank.read_bytes()).hexdigest() != scene['metadata']['raw_banks_sha256']:
                raise ValueError('Bank hash mismatch')
            hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
            with np.load(bank) as data:
                z = np.asarray(data['reference_normalized_return'], float)
                indices = data['reference_indices']
            states = np.asarray(scene['states'])
            features = np.asarray(scene['features'], float)
            if z.shape != (36, PREFIX) or not np.array_equal(indices, np.arange(36)):
                raise ValueError('Unexpected reference bank')
            if not scene['metadata']['common_random_numbers_across_organizations']:
                raise ValueError('Paired episodes required')
            # The additive feature space must match the two-factor model.
            design = np.array([[*(s[0] == v for v in np.unique(states[:, 0])),
                                *(s[1] == v for v in np.unique(states[:, 1]))] for s in states], float)
            rank = np.linalg.matrix_rank(design)
            if np.linalg.matrix_rank(features) != rank or np.linalg.matrix_rank(np.c_[design, features]) != rank:
                raise ValueError('Features do not span the two-factor additive model')
            scores['cycle_envelope'].append(paired_cycle_h3_upper(states, z, FUTURE_SCORE_DELTA, BET)['upper'])
            scores['pair_baseline'].append(fixed_bet_h3_bounds(features, z, int(scene['baseline']), FUTURE_SCORE_DELTA, BET)['upper'])
        report[context] = {'methods': {name: {'median': float(np.median(values)),
                    'threshold': calibrate_scene_scores(tuple(map(str, seeds)), values, RANK_ALPHA).threshold}
                    for name, values in scores.items()}, 'scene_hashes': hashes}
    print(json.dumps({'scope': 'post hoc; no independent confirmation; methods compared individually',
        'risk': {'rank': RANK_ALPHA, 'future_score': FUTURE_SCORE_DELTA,
                 'h3_marginal_total_per_method_context': RANK_ALPHA+FUTURE_SCORE_DELTA},
        'calibration_scenes_per_context': 68, 'episodes_per_organization': PREFIX,
        'additional_full_catalog_organization_episodes_per_context': 68*36*PREFIX,
        'bet_post_hoc': BET, 'results': report}, indent=2))


if __name__ == '__main__':
    main()

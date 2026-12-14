#!/usr/bin/env python3
"""Recalculate archived BRASIER external comparison after metadata recovery.

This is an accounting and uncertainty reanalysis of archived choices and banks;
it does not rerun decisions or simulations. Reconstructed episode keys and
post-incident bank hashes are not independent provenance attestations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEAL = 'configs/brasier_external_cohort_v1_seal.json'
RESULTS = 'outputs/brasier-external-recovery-orchestrator-20261205/analysis-primary/results.json'
RECOVERY = 'outputs/brasier-external-reconstructed-20261205'
PROVENANCE = f'{RECOVERY}/recovery_provenance.json'
REPLAY = 'outputs/brasier-external-recovery-orchestrator-20261205/replay-audit.json'
PINNED = {
    SEAL: '8786d9ef5c202e506e1f857530ca76ec8bd527f89310436bd8e8d5c78b3d65fb',
    RESULTS: 'cd378a4f729aac573b8399f5fc028bbef00f920c54b20b7ac16f402d757a30b2',
    PROVENANCE: 'fffe74cec29a0c048f404b24ee7d4c65bcbd3776370866e53473922d958f2b0c',
    REPLAY: 'ed35a3c7398b7381d23accfccb9c676e1486506710a877262580e85f1b6359b2',
}
COMPARATORS = ('rage_budgeted', 'alieva_single_phase', 'od_linbai', 'sequential_halving')
VIEWS = ('all_36', 'common_11')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads((ROOT / path).read_text())


def close(a, b, label, tol=1e-10):
    require(np.allclose(a, b, rtol=0, atol=tol), f'{label}: {a!r} != {b!r}')


def pair_radius(a, b, delta):
    diff = a - b
    n = len(diff)
    require(n >= 2 and 0 < delta < 1, 'radius inputs')
    ell = math.log(4 / delta)
    return float(np.sqrt(2 * np.var(diff, ddof=1) * ell / n) + 14 * ell / (3 * (n - 1)))


def bootstrap(bounds):
    lo, hi = np.asarray(bounds, dtype=float).T
    require(len(lo) == 40 and np.all(lo <= hi), 'invalid scene intervals')
    if np.ptp(lo) == 0 and np.ptp(hi) == 0:
        return None
    rng = np.random.default_rng(551244)
    low, high = [], []
    for start in range(0, 20000, 512):
        n = min(start + 512, 20000) - start
        draw = rng.integers(0, 40, size=(n, 40))
        low.extend(lo[draw].mean(axis=1))
        high.extend(hi[draw].mean(axis=1))
    tail = .04 / (2 * 8)
    return [float(np.quantile(low, tail)), float(np.quantile(high, 1-tail))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='write JSON; never overwrite')
    args = parser.parse_args()
    for name, sha in PINNED.items():
        require(digest(ROOT / name) == sha, f'pinned hash mismatch: {name}')
    protocol, analysis, provenance, replay = (load(p) for p in (SEAL, RESULTS, PROVENANCE, REPLAY))
    require(analysis['protocol_sha256'] == PINNED[SEAL] == provenance['protocol_sha256'], 'seal mismatch')
    require(provenance['count'] == 80 and 'post-failure' in provenance['kind'], 'provenance metadata')
    require(replay['status'] == 'pass', 'one-unit replay receipt')
    expected = {(ctx, seed) for ctx, seeds in protocol['seeds'].items() for seed in seeds}
    require(len(expected) == 80 and len({seed for _, seed in expected}) == 80, 'seed uniqueness')
    scenes = {(s['context'], s['seed']): s for s in analysis['scenes']}
    require(len(analysis['scenes']) == 80 and set(scenes) == expected, 'scene identities')
    comparisons = {(ctx, view, name): [] for ctx in protocol['seeds'] for view in VIEWS for name in COMPARATORS}
    point_sums = {(ctx, view, name): [] for ctx in protocol['seeds'] for view in VIEWS for name in COMPARATORS}
    bounds_by_seed = {}
    status_quo = Counter()
    checked_method_views = 0
    for ctx, seed in sorted(expected):
        folder = ROOT / RECOVERY / 'units' / str(seed)
        manifest = json.loads((folder / 'manifest.json').read_text())
        require(manifest['context'] == ctx and manifest['seed'] == seed, 'manifest identity')
        require(manifest['protocol_sha256'] == PINNED[SEAL], 'unit seal mismatch')
        require(manifest['recovery']['episode_keys_attestation'].startswith('Reconstructed'), 'lost provenance disclosure')
        require(digest(folder / 'banks.npz') == manifest['bank_sha256'], 'bank hash')
        keys = manifest['episode_keys']
        obskeys, refkeys, calkeys = keys['observations'], keys['reference'], keys['calibration']
        require(len(obskeys) == len(set(obskeys)) == 2816 and len(refkeys) == len(set(refkeys)) == 4096,
                'key counts or duplicates')
        require(not (set(obskeys) & set(refkeys) or set(calkeys) & (set(obskeys) | set(refkeys))), 'overlapping reconstructed keys')
        with np.load(folder / 'banks.npz', allow_pickle=False) as data:
            require(data['observations_normalized_return'].shape == (11, 2816), 'observation bank shape')
            ref = data['reference_normalized_return'].copy()
            require(ref.shape == (36, 4096), 'reference bank shape')
            require(np.array_equal(data['observations_indices'], manifest['experiments']), 'observation ordering')
            require(np.array_equal(data['reference_indices'], np.arange(36)), 'reference ordering')
            for k in ('observations_normalized_return', 'reference_normalized_return'):
                x = data[k]
                require(np.isfinite(x).all() and (x >= 0).all() and (x <= 1).all(), 'return support')
        costs, base, experiments = np.asarray(manifest['costs']), manifest['baseline'], set(manifest['experiments'])
        means = ref.mean(axis=1)
        net = means - costs
        scene = scenes[ctx, seed]
        for view in VIEWS:
            targets = set(manifest['targets']) if view == 'all_36' else experiments
            oracle = max(net[list(targets)])
            item = scene['views'][view]
            methods = item['methods']
            i = methods['conditioned']['selected_index']
            decision_meta = item['decisions']
            require(decision_meta['budget'] == 2816 and decision_meta['equal_episodes_per_observed_organization'] == 256, 'CORA budget')
            require(decision_meta['cora_selected'] == i, 'CORA selected-target metadata')
            for method in COMPARATORS:
                decision = decision_meta[method]
                require(decision['selected_index'] == methods[method]['selected_index'], 'baseline selected-target metadata')
                require(0 <= decision['queries'] <= 2816, 'baseline budget')
                if method in ('od_linbai', 'sequential_halving'):
                    require(decision['selected_index'] in experiments, 'baseline not in measurable targets')
            require(i in targets, 'CORA proposal outside target set')
            status_quo[ctx, view] += i == base
            for name, m in methods.items():
                j = m['selected_index']
                require(j in targets, 'proposal outside target set')
                require(m['abstention'] == (j == base) and m['untested'] == (j not in experiments), 'decision flags')
                gain = float(net[j] - means[base])
                close(m['net_gain_reference_point'], gain, 'gain')
                close(m['regret_reference_point'], oracle-net[j], 'regret')
                radius = 0. if j == base else pair_radius(ref[j], ref[base], .01/(80*2*len(methods)))
                close(m['gain_interval_reference_only'], [gain-radius, gain+radius], 'gain interval')
                checked_method_views += 1
            for name in COMPARATORS:
                j = methods[name]['selected_index']
                point = float(net[j] - net[i])
                radius = 0. if i == j else pair_radius(ref[j], ref[i], .01/(80*2*len(COMPARATORS)))
                bounds = [point-radius, point+radius]
                previous = item['paired_regret_cora_minus_comparator'][name]
                close(previous['point'], point, 'paired point')
                close(previous['reference_interval'], bounds, 'paired interval')
                comparisons[ctx, view, name].append(bounds)
                bounds_by_seed[ctx, view, name, seed] = bounds
                point_sums[ctx, view, name].append(point)
    output = {}
    for (ctx, view, name), bounds in comparisons.items():
        # Original analysis orders scenes exactly as the protocol seed list.
        # Use the recomputed bounds in protocol order for the registered draws.
        ordered_bounds = [bounds_by_seed[ctx, view, name, seed] for seed in protocol['seeds'][ctx]]
        ci = bootstrap(ordered_bounds)
        archived = analysis['summaries'][ctx][view][name]
        close(ci, archived['scene_bootstrap_interval'], 'bootstrap interval')
        close(np.mean(point_sums[ctx, view, name]), archived['point_mean'], 'paired group mean')
        output.setdefault(ctx, {}).setdefault(view, {})[name] = {
            'n': 40, 'point_mean': float(np.mean(point_sums[ctx, view, name])), 'interval': ci}
    require(status_quo['forecast_day','all_36'] == 40 and status_quo['open_season','all_36'] == 40,
            'unexpected CORA status quo count')
    result = {'status': 'passed', 'pinned_sha256': PINNED, 'territories': len(expected),
              'checked_method_views': checked_method_views,
              'conditioned_status_quo': {f'{c}/{v}': status_quo[c,v] for c in protocol['seeds'] for v in VIEWS},
              'comparisons': output,
              'limitations': ['All original Grid5000 workers failed during manifest serialization.',
                  'Bank hashes were first computed after failure, and episode keys reconstructed without independent attestation.',
                  'This script does not rerun decisions, optimizers, simulators, or independently reconstruct organizational costs.',
                  'Coverage of Monte Carlo radii requires bounded returns and independent episodes; bootstrap assumes independent territories and is approximate.',
                  'H3 is assumed, not established for these territories; CORA suggestions are conditional.',
                  'Checking current hashes is not independent timestamping or attestation of the original execution.']}
    if args.output:
        require(not args.output.exists(), 'Refusing to overwrite output')
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

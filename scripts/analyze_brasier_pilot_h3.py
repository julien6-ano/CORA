#!/usr/bin/env python3
"""Post-hoc H3 precision of whatever BRASIER pilot prefixes are available.

This never reads final data or chooses a deployment. All differences use the
same reference bank and family-wise risk budget, with planned missing prefixes
and territories retained in the output. Catalogue reconstruction is verified
against the snapshot source and pilot manifest, then against a frozen plan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from cora.reconfiguration.marginal_h3 import minimax_residual_bounds
from cora.reconfiguration.paired_h3 import paired_minimax_residual_bounds
from run_brasier_precision_prefix_pilot import PREFIXES, SEEDS

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('unpaired_hoeffding', 'paired_hoeffding', 'paired_bernstein')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def per_scene_comparison(features, values, baseline, delta):
    """Risk delta applies to each method, simultaneous across its targets."""
    x, z = np.asarray(features, float), np.asarray(values, float)
    if x.ndim != 2 or z.ndim != 2 or len(x) != len(z) or len(z) < 2 or z.shape[1] < 2:
        raise ValueError('Mismatched or insufficient data')
    if not np.isfinite(z).all() or np.any((z < 0) | (z > 1)):
        raise ValueError('Return support must be exactly [0,1]')
    radius = math.sqrt(math.log(2 * len(z) / delta) / (2 * z.shape[1]))
    plain = minimax_residual_bounds(x, z.mean(axis=1), np.full(len(z), radius))
    # Identical known physical support and constant model as paired_h3.
    plain['upper'] = min(plain['upper'], .5 + plain['numerical_tolerance'])
    return {'unpaired_hoeffding': plain,
            'paired_hoeffding': paired_minimax_residual_bounds(x, z, baseline, delta, 'hoeffding'),
            'paired_bernstein': paired_minimax_residual_bounds(x, z, baseline, delta, 'bernstein')}


def validate_provenance(state):
    needed = ['src/cora/server/storage.py', 'src/cora/reconfiguration/physical.py',
              'src/cora/constrained/features.py', 'src/cora/reconfiguration/paths.py']
    # Pinned dependency files are additionally checked by load_brasier().
    stored = state['source_hashes']
    for path in needed:
        if path not in stored or sha(ROOT / path) != stored[path]:
            raise ValueError('Catalogue reconstruction source differs from pilot snapshot: ' + path)
    provenance = 'third_party/brasier/CORA_PROVENANCE.json'
    if provenance not in stored or sha(ROOT / provenance) != stored[provenance]:
        raise ValueError('BRASIER provenance differs from pilot snapshot')


def reconstruct_catalogue(context, seed, manifest, frozen_plan):
    from cora.reconfiguration.physical import NativeAdapter
    profile = {'domain': 'brasier', 'context': context, 'controller': 'scripted_fixed'}
    config = {'gamma': 1., 'horizon': {'brasier': 120}, 'edit_cost': .25, 'chunk_steps': 120}
    adapter = NativeAdapter(profile, config, seed)
    states = [list(s) for s in adapter.states]
    if (states != frozen_plan['states'] or not np.array_equal(adapter.features, frozen_plan['features'])
            or int(adapter.baseline) != manifest['baseline'] or int(adapter.baseline) != frozen_plan['baseline']):
        raise ValueError('Reconstructed catalogue/features/baseline differ from frozen plan or manifest')
    if len(states) != 36:
        raise ValueError('Expected full 36-organization catalogue')
    return np.asarray(adapter.features, dtype=float)


def run(folder, state, frozen, feature_provider=reconstruct_catalogue):
    results, missing = [], []
    # Family-wise .05 allocated across all 8 territories, 3 planned prefix
    # lengths and 3 methods, even if some units or prefixes are unfinished.
    per_method_delta = .05 / (sum(len(s) for s in SEEDS.values()) * len(PREFIXES) * len(METHODS))
    for context, seeds in SEEDS.items():
        for seed in seeds:
            unit = folder / 'units' / str(seed)
            manifest_path = unit / 'manifest.json'
            if not manifest_path.exists():
                missing.extend([{'context': context, 'seed': seed, 'prefix': n, 'reason': 'manifest absent'} for n in PREFIXES])
                continue
            manifest = json.loads(manifest_path.read_text())
            if manifest['context'] != context or manifest['scene_seed'] != seed or tuple(manifest['prefixes']) != PREFIXES:
                raise ValueError('Pilot manifest identity mismatch')
            plan = frozen['plans'][f'brasier/{context}/full']
            features = feature_provider(context, seed, manifest, plan)
            prior = None
            for n in PREFIXES:
                info, file = unit / f'prefix-{n}.json', unit / f'prefix-{n}.npz'
                if not info.exists() or not file.exists():
                    missing.append({'context': context, 'seed': seed, 'prefix': n, 'reason': 'prefix not yet archived'})
                    continue
                report = json.loads(info.read_text())
                digest = sha(file)
                if report['n'] != n or report['array_sha256'] != digest:
                    raise ValueError('Prefix hash or identity mismatch')
                with np.load(file, allow_pickle=False) as data:
                    indices = data['reference_indices']
                    values = data['reference_normalized_return']
                    if not np.array_equal(indices, np.arange(36)) or values.shape != (36, n):
                        raise ValueError('Incomplete or reordered reference catalogue')
                    if prior is not None and not np.array_equal(prior, values[:, :prior.shape[1]]):
                        raise ValueError('Earlier reference prefix differs')
                    bounds = per_scene_comparison(features, values, manifest['baseline'], per_method_delta)
                    prior = values.copy()
                results.append({'context': context, 'seed': seed, 'prefix': n, 'bank_sha256': digest,
                                'manifest_sha256': sha(manifest_path), 'reference_cost_organization_episodes': 36*n,
                                'features_sha256': hashlib.sha256(features.tobytes()).hexdigest(),
                                'per_method_delta': per_method_delta, 'bounds': bounds})
    return {'records': results, 'missing': missing, 'planned_territories': sum(map(len, SEEDS.values())),
            'planned_prefixes': list(PREFIXES), 'methods': METHODS,
            'risk_budget': {'total_all_planned_scene_prefix_methods': .05, 'per_scene_prefix_method': per_method_delta},
            'scope': 'Retrospective development-pilot diagnostic; not final H3 calibration or a deployment decision. ' 
                     'Conditional on iid bounded episodes, shared column keys and numerical LP tolerance. ' 
                     'Prefixes are nested and costs must not be added across them.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', required=True, type=Path)
    parser.add_argument('--state', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Refusing to overwrite an existing analysis')
    state = json.loads(args.state.read_text())
    validate_provenance(state)
    frozen_path = ROOT / 'configs/decision_probe_plans_v2.json'
    frozen = json.loads(frozen_path.read_text())
    results = run(args.pilot, state, frozen)
    sources = [Path(__file__), ROOT/'src/cora/reconfiguration/paired_h3.py',
               ROOT/'src/cora/reconfiguration/marginal_h3.py', ROOT/'src/cora/reconfiguration/paired_concentration.py', frozen_path]
    results['analysis_source_sha256'] = {str(p.relative_to(ROOT)): sha(p) for p in sources}
    results['pilot_snapshot_sha256'] = state['snapshot_sha256']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'records': len(results['records']), 'missing': len(results['missing']),
                      'per_method_delta': results['risk_budget']['per_scene_prefix_method']}, indent=2))


if __name__ == '__main__':
    main()

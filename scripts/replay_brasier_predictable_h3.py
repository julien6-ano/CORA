"""Compare paired H3 score bounds on already-inspected BRASIER pilot banks.

This diagnostic uses complete reference catalogues from development scenes.
It is not a calibration on independent scenes, not a decision procedure, and
never supplies reference data to a selector.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import scipy

from audit_brasier_precision_prefix_pilot import audit
from replay_brasier_paired_bound_net import sha
from replay_brasier_predictable_affine import reconstruct_catalogues
from run_brasier_precision_prefix_pilot import PREFIXES, SEEDS
from cora.reconfiguration.paired_h3 import paired_minimax_residual_bounds


def compare_bank(catalogue, manifest, values, ids, delta):
    features = np.asarray(catalogue['features'], dtype=float)
    values = np.asarray(values, dtype=float)
    ids = list(map(int, ids))
    if (features.ndim != 2 or features.shape[0] != len(ids)
            or ids != list(range(len(ids))) or values.ndim != 2 or values.shape[0] != len(ids)
            or catalogue['baseline'] != manifest['baseline']):
        raise ValueError('Reference catalogue or baseline differs from reconstructed source')
    output = {}
    for method in ('bernstein', 'predictable'):
        score = paired_minimax_residual_bounds(features, values, catalogue['baseline'], delta, method)
        output[method] = {key: score[key] for key in ('lower', 'upper', 'point', 'numerical_tolerance')}
    return output


def replay(pilot_root, catalogues):
    root = Path(pilot_root)
    checked = audit(root)
    expected = {(c, s, n) for c, seeds in SEEDS.items() for s in seeds for n in PREFIXES}
    actual = {(z['context'], z['seed'], z['prefix']) for z in checked['verified_prefixes']}
    if actual != expected or len(checked['verified_prefixes']) != len(expected):
        raise ValueError('Complete historical development pilot required')
    if catalogues.get('seeds') != {k: list(v) for k, v in SEEDS.items()}:
        raise ValueError('Frozen and current territory lists differ')
    items = catalogues['items']
    table = {(v['context'], v['scene_seed']): v for v in items}
    scene_set = {(c, s) for c, seeds in SEEDS.items() for s in seeds}
    if len(table) != len(items) or set(table) != scene_set:
        raise ValueError('Reconstructed catalogues do not cover expected territories')
    rows = []
    for context, seed in sorted(scene_set):
        folder = root / 'units' / str(seed)
        manifest_path = folder / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        bank = folder / 'prefix-4096.npz'
        try:
            with np.load(bank, allow_pickle=False) as data:
                result = compare_bank(table[(context, seed)], manifest,
                                      data['reference_normalized_return'], data['reference_indices'],
                                      .05 / len(scene_set))
            rows.append({'context': context, 'scene_seed': seed, 'status': 'ok',
                         'input_sha256': sha(bank), 'manifest_sha256': sha(manifest_path), **result})
        except Exception as error:
            rows.append({'context': context, 'scene_seed': seed, 'status': 'failed',
                         'exception_type': type(error).__name__, 'error': str(error),
                         'input_sha256': sha(bank), 'manifest_sha256': sha(manifest_path)})
    return {'format': 'cora-brasier-predictable-h3-development-v1',
            'scope': ('Retrospective diagnostic on development reference catalogues, not independent H3 '
                      'calibration, a decision, a deployment authorization or a proof of assumptions.'),
            'risk_scope': ('Each fixed method separately receives 0.05/8 per territory and a union '
                           'over all non-baseline contrasts. The method and horizon must be fixed in '
                           'advance; post-hoc method selection needs another allocation.'),
            'assumptions': ('[0,1] return support for every organization, scene-conditional iid '
                            'paired episode columns, exchangeability for any future scene calibration, '
                            'valid original identities and floating-point LP accuracy are not verified.'),
            'episodes_per_organization': 4096, 'rollout_horizon': 120,
            'family_error': .05, 'successes': sum(r['status'] == 'ok' for r in rows),
            'failures': sum(r['status'] != 'ok' for r in rows), 'rows': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    if any(output.is_relative_to(path) for path in (args.archive_root.resolve(),
            (repository / 'outputs').resolve(), (repository / 'imports').resolve())):
        raise ValueError('Output must be outside archived inputs')
    state = json.loads((args.archive_root / 'state.json').read_text())
    catalogues = reconstruct_catalogues(args.archive_root / 'snapshot.tar.gz', state)
    report = replay(args.archive_root / 'retrieved', catalogues)
    paths = (Path(__file__), repository / 'scripts/replay_brasier_predictable_affine.py',
             repository / 'scripts/replay_brasier_paired_bound_net.py',
             repository / 'scripts/audit_brasier_precision_prefix_pilot.py',
             repository / 'scripts/run_brasier_precision_prefix_pilot.py',
             repository / 'src/cora/reconfiguration/paired_h3.py',
             repository / 'src/cora/reconfiguration/paired_concentration.py',
             repository / 'src/cora/reconfiguration/predictable_paired_confidence.py',
             repository / 'src/cora/reconfiguration/marginal_h3.py')
    report.update(snapshot_sha256=state['snapshot_sha256'],
                  reconstructed_runtime={k: catalogues[k] for k in ('python', 'jax', 'numpy')},
                  analysis_runtime={'python': sys.version, 'numpy': np.__version__, 'scipy': scipy.__version__},
                  code_fingerprints_scope='Named source files only, not a complete binary environment.',
                  source_sha256={path.name: sha(path) for path in paths})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f"Replayed {report['successes']} territories; failures: {report['failures']}.")


if __name__ == '__main__':
    main()

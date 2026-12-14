"""Retrospective fixed-design affine proposal comparison on BRASIER pilot data.

No simulations or deployments are performed. The two selectors use the same
observations, public weights and costs. All analyses are development-only.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import scipy

from audit_brasier_precision_prefix_pilot import audit
from replay_brasier_paired_bound_net import sha, unpack_checked
from run_brasier_precision_prefix_pilot import PREFIXES, SEEDS
from cora.reconfiguration.paired_affine import paired_affine_intervals
from cora.reconfiguration.predictable_paired_affine import predictable_paired_affine_intervals


_CHILD = r'''
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root / 'src'))
sys.path.insert(0, str(root / 'scripts'))
import jax
import numpy as np
from cora.reconfiguration.physical import NativeAdapter
from cora.reconfiguration.prospective_brasier import fixed_experiments
from run_brasier_precision_prefix_pilot import SEEDS
items = []
for context, seeds in SEEDS.items():
    for seed in seeds:
        profile = {'domain': 'brasier', 'context': context, 'controller': 'scripted_fixed'}
        config = {'gamma': 1., 'horizon': {'brasier': 120}, 'edit_cost': .25, 'chunk_steps': 120}
        a = NativeAdapter(profile, config, seed)
        e = fixed_experiments(a.features, a.baseline, list(range(len(a.states))), 11)
        items.append({'context': context, 'scene_seed': seed, 'baseline': int(a.baseline),
                      'costs': np.asarray(a.costs, dtype=float).tolist(),
                      'features': np.asarray(a.features, dtype=float).tolist(),
                      'targets': list(map(int, a.targets)), 'experiments': list(map(int, e))})
Path(sys.argv[2]).write_text(json.dumps({'items': items, 'seeds': SEEDS, 'python': sys.version,
                                       'jax': jax.__version__, 'numpy': np.__version__}, allow_nan=False))
'''


def reconstruct_catalogues(snapshot, state, *, timeout=60):
    """Use recorded source files in a temporary process, under local libraries."""
    with tempfile.TemporaryDirectory(prefix='cora-frozen-affine-') as name:
        root = Path(name)
        unpack_checked(snapshot, state, root)
        path = root / 'catalogues.json'
        env = os.environ.copy()
        env.update(JAX_PLATFORMS='cpu', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   PYTHONPATH=f'{root / "src"}:{root / "scripts"}')
        subprocess.run([sys.executable, '-c', _CHILD, str(root), str(path)], cwd=root, env=env,
                       check=True, timeout=timeout, capture_output=True, text=True)
        return json.loads(path.read_text())


def compare_scene(catalogue, manifest, values, ids, delta):
    """Compare paired affine proposals under one shared fixed input plan."""
    x = np.asarray(catalogue['features'], dtype=float)
    c = np.asarray(catalogue['costs'], dtype=float)
    ids = list(map(int, ids))
    if (catalogue['baseline'] != manifest['baseline'] or ids != manifest['experiment_ids']
            or ids != catalogue['experiments']):
        raise ValueError('Archived and reconstructed experiment identities disagree')
    if (x.ndim != 2 or x.shape[1] < 1 or x.shape[0] != len(c) or not np.all(x[:, 0] == 1.)
            or catalogue['targets'] != list(range(len(c)))):
        raise ValueError('A complete reachable catalog with an intercept is required')
    # Under the external assumption that all target means lie in [0,1], the
    # constant additive predictor 1/2 has uniform residual at most 1/2.
    old = paired_affine_intervals(x, ids, values, c, .5, baseline=catalogue['baseline'],
                                  targets=catalogue['targets'], delta=delta, method='bernstein')
    new = predictable_paired_affine_intervals(x, ids, values, c, .5, baseline=catalogue['baseline'],
                                              targets=catalogue['targets'], delta=delta)
    for left, right in zip(old['intervals'], new['intervals']):
        if left['target'] != right['target'] or left['identifiable'] != right['identifiable']:
            raise ValueError('The fixed designs disagree about target identity')
        if left['identifiable'] and not np.allclose(left['weights'], right['weights'], rtol=0., atol=1e-12):
            raise ValueError('Selectors did not use the same pre-outcome weights')
    output = {}
    for name, result in (('previous', old), ('predictable', new)):
        selected = result['suggested_index']
        selected_row = next(row for row in result['intervals'] if row['target'] == selected)
        output[name] = {'proposed_index': selected, 'untested': selected not in ids,
                        'retains_status_quo': selected == catalogue['baseline'],
                        'numerical_lower_bound': selected_row['lower'], 'adoption_authorized': False}
    return output


def replay(pilot_root, catalogues):
    """Replay all available fixed pilot territories at its 4096 prefix."""
    pilot_root = Path(pilot_root)
    checked = audit(pilot_root)
    expected = {(c, s, n) for c, seeds in SEEDS.items() for s in seeds for n in PREFIXES}
    actual = {(z['context'], z['seed'], z['prefix']) for z in checked['verified_prefixes']}
    if actual != expected or len(checked['verified_prefixes']) != len(expected):
        raise ValueError('The complete historical development pilot is required')
    if catalogues.get('seeds') != {k: list(v) for k, v in SEEDS.items()}:
        raise ValueError('Frozen source and current scene lists disagree')
    items = catalogues['items']
    table = {(v['context'], v['scene_seed']): v for v in items}
    expected_scenes = {(c, s) for c, seeds in SEEDS.items() for s in seeds}
    if len(table) != len(items) or set(table) != expected_scenes:
        raise ValueError('Reconstructed catalogs do not cover the expected territories')
    rows = []
    for context, seed in sorted(expected_scenes):
        folder = pilot_root / 'units' / str(seed)
        manifest = json.loads((folder / 'manifest.json').read_text())
        archive = folder / 'prefix-4096.npz'
        try:
            with np.load(archive, allow_pickle=False) as data:
                result = compare_scene(table[(context, seed)], manifest,
                    data['observations_normalized_return'], data['observations_indices'], .05 / len(expected_scenes))
            rows.append({'context': context, 'scene_seed': seed, 'status': 'ok',
                         'input_sha256': sha(archive), **result})
        except Exception as error:
            rows.append({'context': context, 'scene_seed': seed, 'status': 'failed',
                         'exception_type': type(error).__name__, 'error': str(error),
                         'input_sha256': sha(archive)})
    return {'format': 'cora-brasier-predictable-affine-development-v1',
            'scope': ('Retrospective pilot, methods compared after data inspection; not confirmatory. '
                      'No simulator was run and no physical deployment was authorized.'),
            'h3_scope': ('eta=0.5 follows from the intercept and support [0,1] for all target means. '
                         'This support and actual shortest costs are externally assumed, not verified here.'),
            'risk_scope': ('Each fixed method separately receives 0.05/8 per territory and a union over '
                           'all target contrasts. Episode order and count are fixed, and each weighted '
                           'contrast requires a constant conditional mean across episodes. Selecting a '
                           'method after seeing data requires extra allocation.'),
            'cost_scope': ('Catalogs and costs reconstructed from archived sources under local libraries; '
                           'the complete execution environment and paths are not independently established.'),
            'episodes_per_organization': 4096, 'rollout_horizon': 120,
            'structural_bound': .5, 'family_error': .05,
            'successes': sum(row['status'] == 'ok' for row in rows),
            'failures': sum(row['status'] != 'ok' for row in rows), 'rows': rows}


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
    catalogs = reconstruct_catalogues(args.archive_root / 'snapshot.tar.gz', state)
    report = replay(args.archive_root / 'retrieved', catalogs)
    report.update(snapshot_sha256=state['snapshot_sha256'],
                  reconstructed_runtime={k: catalogs[k] for k in ('python', 'jax', 'numpy')},
                  analysis_runtime={'python': sys.version, 'numpy': np.__version__, 'scipy': scipy.__version__},
                  code_fingerprints_scope=('Named source files only; not a complete binary or dependency environment.'),
                  source_sha256={Path(p).name: sha(p) for p in (__file__,
                    repository / 'scripts/replay_brasier_paired_bound_net.py',
                    repository / 'scripts/audit_brasier_precision_prefix_pilot.py',
                    repository / 'scripts/run_brasier_precision_prefix_pilot.py',
                    repository / 'src/cora/reconfiguration/box_reconstruction.py',
                    repository / 'src/cora/reconfiguration/paired_concentration.py',
                    repository / 'src/cora/reconfiguration/paired_affine.py',
                    repository / 'src/cora/reconfiguration/predictable_paired_affine.py',
                    repository / 'src/cora/reconfiguration/predictable_paired_confidence.py')})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f"Replayed {report['successes']} territories; failures: {report['failures']}.")


if __name__ == '__main__':
    main()

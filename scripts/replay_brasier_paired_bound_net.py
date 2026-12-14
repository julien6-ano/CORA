"""Reconstruct historical pilot costs and compare paired net bounds retrospectively.

This is a development diagnostic, not preregistered or confirmatory. The
archived snapshot and manifests are internally checked, not independently
authenticated. No observations, code or references are changed in outputs/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import tempfile

import numpy as np

from audit_brasier_precision_prefix_pilot import audit
from run_brasier_precision_prefix_pilot import PREFIXES, SEEDS
from cora.reconfiguration.paired_concentration import paired_intervals
from cora.reconfiguration.predictable_paired_confidence import predictable_paired_intervals


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def unpack_checked(snapshot, state, directory):
    """Extract only regular relative files, verifying the recorded source hashes."""
    if sha(snapshot) != state.get('snapshot_sha256'):
        raise ValueError('Snapshot does not match the recorded hash')
    hashes = state.get('source_hashes')
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError('Snapshot source hashes are required')
    with tarfile.open(snapshot) as archive:
        members = archive.getmembers()
        names = [m.name for m in members]
        if (len(members) > 2000 or len(set(names)) != len(names)
                or sum(m.size for m in members if m.isfile()) > 50_000_000):
            raise ValueError('Unsupported snapshot size or duplicate paths')
        for member in members:
            path = PurePosixPath(member.name)
            if (path.is_absolute() or '..' in path.parts or not (member.isfile() or member.isdir())):
                raise ValueError('Snapshot contains an unsafe entry')
        archive.extractall(directory, filter='data')
    root = Path(directory).resolve()
    for name, expected in hashes.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha(path) != expected:
            raise ValueError('A source does not match the recorded snapshot')


_CHILD = r'''
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root / 'src'))
sys.path.insert(0, str(root / 'scripts'))
import jax
import numpy as np
from cora.reconfiguration.physical import NativeAdapter
from run_brasier_precision_prefix_pilot import SEEDS
items = []
for context, seeds in SEEDS.items():
    for seed in seeds:
        profile = {'domain': 'brasier', 'context': context, 'controller': 'scripted_fixed'}
        config = {'gamma': 1., 'horizon': {'brasier': 120}, 'edit_cost': .25, 'chunk_steps': 120}
        adapter = NativeAdapter(profile, config, seed)
        items.append({'context': context, 'scene_seed': seed, 'baseline': int(adapter.baseline),
                      'costs': np.asarray(adapter.costs, dtype=float).tolist()})
Path(sys.argv[2]).write_text(json.dumps({'items': items, 'seeds': SEEDS, 'python': sys.version,
                                       'jax': jax.__version__, 'numpy': np.__version__}, allow_nan=False))
'''


def reconstruct_costs(snapshot, state, *, timeout=60):
    with tempfile.TemporaryDirectory(prefix='cora-frozen-cost-') as name:
        directory = Path(name)
        unpack_checked(snapshot, state, directory)
        result = directory / 'costs.json'
        env = os.environ.copy()
        env.update(JAX_PLATFORMS='cpu', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   PYTHONPATH=f'{directory / "src"}:{directory / "scripts"}')
        subprocess.run([sys.executable, '-c', _CHILD, str(directory), str(result)],
                       cwd=directory, env=env, check=True, timeout=timeout, capture_output=True, text=True)
        return json.loads(result.read_text())


def compare_observations(values, ids, baseline, costs, delta):
    """Compute paired bounds on exactly the archived observed organizations."""
    ids = np.asarray(ids)
    costs = np.asarray(costs, dtype=float)
    if (ids.ndim != 1 or len(ids) != len(values) or len(set(map(int, ids))) != len(ids)
            or not np.issubdtype(ids.dtype, np.integer) or not np.isfinite(costs).all()
            or np.any(costs < 0) or np.any(ids < 0) or np.any(ids >= len(costs))):
        raise ValueError('Invalid observed organizations or reconstructed costs')
    base = np.flatnonzero(ids == baseline)
    if len(base) != 1 or costs[baseline] != 0:
        raise ValueError('Invalid reconstructed baseline')
    old = paired_intervals(values, int(base[0]), delta=delta, method='bernstein')
    new = predictable_paired_intervals(values, int(base[0]), delta=delta)
    if np.any(new['empty']) or not np.array_equal(old['indices'], new['indices']):
        raise ValueError('Empty predictable interval or incompatible contrasts')
    chosen_costs = costs[ids[old['indices']]]
    return {'contrast_count': len(chosen_costs),
            'previous_raw_positive': int(np.sum(old['lower'] > 0)),
            'predictable_raw_positive': int(np.sum(new['lower'] > 0)),
            'previous_net_positive': int(np.sum(old['lower'] - chosen_costs > 0)),
            'predictable_net_positive': int(np.sum(new['lower'] - chosen_costs > 0)),
            'previous_median_net_signal': float(np.median(old['mean'] - chosen_costs))}


def replay(pilot_root, reconstructed):
    """Check every original observation bank, then compare both risk allocations."""
    pilot_root = Path(pilot_root)
    checked = audit(pilot_root)
    expected = {(c, s, n) for c, seeds in SEEDS.items() for s in seeds for n in PREFIXES}
    actual = {(z['context'], z['seed'], z['prefix']) for z in checked['verified_prefixes']}
    if actual != expected or len(checked['verified_prefixes']) != len(expected):
        raise ValueError('The complete historical development pilot is required')
    if reconstructed.get('seeds') != {k: list(v) for k, v in SEEDS.items()}:
        raise ValueError('Frozen source and current pilot scene lists disagree')
    items = reconstructed.get('items')
    if not isinstance(items, list):
        raise ValueError('Reconstructed costs are required')
    table = {(v['context'], v['scene_seed']): v for v in items}
    if len(table) != len(items) or set(table) != {(c, s) for c, seeds in SEEDS.items() for s in seeds}:
        raise ValueError('Reconstructed costs do not cover the expected territories')
    rows = []
    for context, seed, n in sorted(expected):
        folder = pilot_root / 'units' / str(seed)
        manifest = json.loads((folder / 'manifest.json').read_text())
        historical = json.loads((folder / f'prefix-{n}.json').read_text())['observations']
        entry = table[(context, seed)]
        if entry['baseline'] != manifest['baseline']:
            raise ValueError('Reconstructed and archived baseline disagree')
        archive = folder / f'prefix-{n}.npz'
        with np.load(archive, allow_pickle=False) as data:
            ids, values = data['observations_indices'], data['observations_normalized_return']
            if list(map(int, ids)) != manifest['experiment_ids']:
                raise ValueError('Archived observation order differs from its manifest')
            per_bank = compare_observations(values, ids, entry['baseline'], entry['costs'], .05)
            family = compare_observations(values, ids, entry['baseline'], entry['costs'], .05 / 48)
        if (not math.isclose(per_bank['previous_median_net_signal'], historical['net_signal_median'],
                             abs_tol=1e-12, rel_tol=0.)
                or per_bank['previous_net_positive'] != historical['positive_net_lcb_count']):
            raise ValueError('Reconstructed costs do not reproduce the archived net summary')
        rows.append({'context': context, 'scene_seed': seed, 'prefix': n, 'input_sha256': sha(archive),
                     'per_bank_alpha_0_05': per_bank, 'family_alpha_0_05_over_48': family})
    return {'format': 'cora-paired-bound-net-retrospective-development-v1',
            'scope': ('Post hoc development analysis on the same recorded observations; not a new experiment, '
                      'not preregistered, not a physical or arithmetic certificate.'),
            'cost_scope': ('Costs reconstructed from the recorded snapshot under local runtime; the old '
                           'median net signal and positive count match, which does not prove each cost or '
                           'the complete execution environment.'),
            'risk_scope': ('0.05/48 allocates over eight territories, three prefixes and two banks for '
                           'either fixed method, including the reference banks not used in these counts. '
                           'Per-bank 0.05 is secondary and has no simultaneous guarantee across banks or prefixes. '
                           'Selecting a bound method after inspecting data needs further correction.'),
            'assumptions': ('Each paired stream has bounded support and common conditional mean; model-error '
                            'bounds H3, physical transitions and floating-point rounding remain unverified.'),
            'snapshot_sha256': None, 'reconstructed_runtime': {k: reconstructed[k] for k in ('python', 'jax', 'numpy')},
            'source_sha256': {Path(path).name: sha(path) for path in (
                __file__, Path(__file__).with_name('compare_paired_bounds_development.py'),
                Path(__file__).resolve().parents[1] / 'src/cora/reconfiguration/paired_concentration.py',
                Path(__file__).resolve().parents[1] / 'src/cora/reconfiguration/predictable_paired_confidence.py')},
            'historical_net_summaries_checked': len(rows), 'rows': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    if any(output.is_relative_to(p) for p in (args.archive_root.resolve(), (repository / 'outputs').resolve(),
                                               (repository / 'imports').resolve())):
        raise ValueError('Output must be outside archived inputs')
    state = json.loads((args.archive_root / 'state.json').read_text())
    snapshot = args.archive_root / 'snapshot.tar.gz'
    costs = reconstruct_costs(snapshot, state)
    result = replay(args.archive_root / 'retrieved', costs)
    result['snapshot_sha256'] = state['snapshot_sha256']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f"Checked {len(result['rows'])} archived observation banks; development only.")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Post-hoc replay of new selectors on the historical BRASIER external cohort.

The 80 source units have reconstructed metadata after failed producer jobs:
keys and bank hashes are not independently attested. Their original CORA
selections are taken from the archived analysis; no CORA decision is recomputed.
An adaptive selector receives only decision-bank returns at an allowed index and
its global query step. Reference returns are loaded only after every selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from functools import partial
from pathlib import Path

import numpy as np

from cora.benchmarks.conservative_linear import run_conservative_linear
from cora.benchmarks.organization_rl import run_organization_rl
from cora.reconfiguration.retrospective_baselines import run_selector

DECISION_BUDGET = 2816
OBSERVABLE = 11
REFERENCE_COUNT = 4096
CATALOGUE_SIZE = 36
METHOD_NAMES = ('q_learning', 'ppo', 'conservative_linear')
REFERENCE_ALPHA = .01
COHORT_UNITS = 80


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def paired_radius(a, b, delta):
    """Reference-only empirical Bernstein radius for paired [0,1] returns."""
    difference = np.asarray(a, float) - np.asarray(b, float)
    if difference.ndim != 1 or len(difference) < 2 or not 0 < delta < 1:
        raise ValueError('Paired reference data and delta are invalid')
    logarithm = math.log(4 / delta)
    return float(np.sqrt(2 * np.var(difference, ddof=1) * logarithm / len(difference))
                 + 14 * logarithm / (3 * (len(difference) - 1)))


def _valid_keys(manifest):
    keys = manifest['episode_keys']
    if set(keys) != {'calibration', 'observations', 'reference'}:
        raise ValueError('Unexpected episode partitions')
    observations, references, calibration = (keys['observations'], keys['reference'], keys['calibration'])
    if (len(observations) != DECISION_BUDGET or len(references) != REFERENCE_COUNT
        or any(type(x) is not int or x < 0 or x >= 2**32 for x in observations + references + calibration)
        or len(set(observations)) != len(observations) or len(set(references)) != len(references)
        or len(set(calibration)) != len(calibration)
        or set(observations) & set(references) or set(calibration) & (set(observations) | set(references))):
        raise ValueError('Invalid or overlapping reconstructed episode keys')


def load_cohort(protocol_path, reconstructed_root, original_results):
    """Bind historical protocol, recovered units and original CORA decisions."""
    protocol_path = Path(protocol_path).resolve(strict=True)
    reconstructed_root = Path(reconstructed_root).resolve(strict=True)
    original_results = Path(original_results).resolve(strict=True)
    protocol = json.loads(protocol_path.read_text())
    recovery_path = reconstructed_root / 'recovery_provenance.json'
    recovery = json.loads(recovery_path.read_text())
    original = json.loads(original_results.read_text())
    if protocol.get('stage') != 'sealed before new data' or recovery.get('count') != COHORT_UNITS:
        raise ValueError('Unexpected original protocol or recovered cohort')
    if recovery.get('protocol_sha256') != sha256(protocol_path) or original.get('protocol_sha256') != sha256(protocol_path):
        raise ValueError('Original analysis, recovery and protocol differ')
    groups = protocol.get('seeds', {})
    if set(groups) != {'forecast_day', 'open_season'} or any(len(v) != 40 for v in groups.values()):
        raise ValueError('Expected exactly 40 historical territories per context')
    identities = [(context, int(seed)) for context, seeds in groups.items() for seed in seeds]
    if len({seed for _, seed in identities}) != COHORT_UNITS:
        raise ValueError('Historical territory identifiers are duplicated')
    if sorted(recovery['unit_seeds']) != sorted(seed for _, seed in identities):
        raise ValueError('Recovered territory identities differ from the protocol')
    original_rows = {}
    for row in original['scenes']:
        key = (row['context'], row['seed'])
        if key in original_rows:
            raise ValueError('Duplicate historical result')
        original_rows[key] = row
    if set(original_rows) != set(identities):
        raise ValueError('Historical results do not match the cohort')
    return {
        'protocol_path': str(protocol_path), 'protocol_sha256': sha256(protocol_path),
        'reconstructed_root': str(reconstructed_root), 'recovery_sha256': sha256(recovery_path),
        'original_results_path': str(original_results), 'original_results_sha256': sha256(original_results),
        'identities': identities, 'original_rows': original_rows,
    }


def _unit_inputs(cohort, context, seed):
    unit = Path(cohort['reconstructed_root']) / 'units' / str(seed)
    manifest_path = unit / 'manifest.json'
    bank_path = unit / 'banks.npz'
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get('status') != 'complete' or manifest.get('domain') != 'brasier'
        or manifest.get('context') != context or manifest.get('seed') != seed
        or manifest.get('protocol_sha256') != cohort['protocol_sha256']
        or manifest.get('bank_sha256') != sha256(bank_path)):
        raise ValueError('Recovered unit metadata or bank hash mismatch')
    if not isinstance(manifest.get('recovery'), dict):
        raise ValueError('This driver expects an explicitly reconstructed unit')
    _valid_keys(manifest)
    experiments = manifest['experiments']
    targets = manifest['targets']
    if (len(manifest['states']) != CATALOGUE_SIZE or len(experiments) != OBSERVABLE
        or len(set(experiments)) != OBSERVABLE or set(targets) != set(range(CATALOGUE_SIZE))
        or manifest['baseline'] not in experiments):
        raise ValueError('Unexpected experimental or decision catalogue')
    scene = {'domain': 'brasier', 'context': context, 'scene_seed': seed,
             'states': manifest['states'], 'features': manifest['features'], 'costs': manifest['costs'],
             'baseline': manifest['baseline'], 'accessible': experiments, 'targets': targets,
             'experiments': experiments,
             'metadata': {'budget': DECISION_BUDGET, 'observation_counts': [256] * OBSERVABLE}}
    original_row = cohort['original_rows'][(context, seed)]
    cora = original_row['views']['all_36']['methods']['conditioned']['selected_index']
    if cora not in targets:
        raise ValueError('Archived CORA selection is not a deployment target')
    return scene, cora, bank_path, manifest_path


def run_unit(cohort, context, seed, *, run_seed, methods=None):
    """Replay one unit; the selectors never receive references or CORA output."""
    if (context, seed) not in cohort['original_rows']:
        raise ValueError('Unit is not part of the historical cohort')
    if type(run_seed) is not int or run_seed < 0:
        raise ValueError('An explicit nonnegative algorithm seed is required')
    available = {'q_learning': partial(run_organization_rl, 'q_learning'),
                 'ppo': partial(run_organization_rl, 'ppo'),
                 'conservative_linear': run_conservative_linear}
    if methods is None:
        methods = METHOD_NAMES
    if not methods or len(set(methods)) != len(methods) or not set(methods) <= set(available):
        raise ValueError('Unknown or repeated baseline method')
    scene, cora, bank_path, manifest_path = _unit_inputs(cohort, context, seed)
    with np.load(bank_path, allow_pickle=False) as archive:
        ids = np.asarray(archive['observations_indices'])
        observations = np.asarray(archive['observations_normalized_return'], float)
        if (ids.tolist() != scene['experiments'] or observations.shape != (OBSERVABLE, DECISION_BUDGET)
            or not np.isfinite(observations).all() or np.any((observations < 0) | (observations > 1))):
            raise ValueError('Invalid archived decision bank')
        observations = observations.copy()
    lookup = {int(index): row for row, index in enumerate(scene['experiments'])}
    def observe(index, step):
        if index not in lookup or not 0 <= step < DECISION_BUDGET:
            raise ValueError('Request outside historical decision bank')
        return float(observations[lookup[index], step])
    records = []
    for name in methods:
        result = run_selector(scene, available[name], observe, seed=run_seed, config={})
        records.append({'method': name, **result})
    # Load references only after all selector outputs are fixed.
    with np.load(bank_path, allow_pickle=False) as archive:
        ids = np.asarray(archive['reference_indices'])
        reference = np.asarray(archive['reference_normalized_return'], float)
        if (ids.tolist() != list(range(CATALOGUE_SIZE))
            or reference.shape != (CATALOGUE_SIZE, REFERENCE_COUNT)
            or not np.isfinite(reference).all() or np.any((reference < 0) | (reference > 1))):
            raise ValueError('Invalid independent reference bank')
        reference = reference.copy()
    means = reference.mean(axis=1)
    net = means - np.asarray(scene['costs'], float)
    baseline = scene['baseline']
    oracle = float(np.max(net[scene['targets']]))
    for row in records:
        selected = row['selected_index']
        gap = float(net[selected] - net[cora])
        radius = 0. if selected == cora else paired_radius(reference[selected], reference[cora],
                                                            REFERENCE_ALPHA / (COHORT_UNITS * len(METHOD_NAMES)))
        row['evaluation'] = {'selected_gain': float(net[selected] - net[baseline]),
                             'selected_regret': float(oracle - net[selected]),
                             'cora_gain': float(net[cora] - net[baseline]),
                             'cora_regret': float(oracle - net[cora]),
                             'cora_minus_baseline_regret': gap,
                             'paired_reference_radius': radius,
                             'reference_kind': 'independent 4096-episode Monte Carlo bank; paired Bernstein radius'}
    original = cohort['original_rows'][(context, seed)]['views']['all_36']['methods']['conditioned']
    if not np.isclose(oracle - net[cora], original['regret_reference_point'], atol=1e-10, rtol=0):
        raise ValueError('Archived CORA regret does not match the preserved reference bank')
    return {
        'format': 'cora-retrospective-brasier-external-unit-v1',
        'scope': 'post-hoc external cohort replay; original worker manifests failed and metadata/keys were reconstructed',
        'domain': 'brasier', 'context': context, 'access': 'restricted_11_tests_36_targets', 'scene_seed': seed,
        'original_cora_selected_index': cora, 'original_decision_budget': DECISION_BUDGET,
        'new_decision_budget': DECISION_BUDGET, 'equal_decision_budget': True,
        'run_seed': run_seed, 'source_manifest_sha256': sha256(manifest_path),
        'decision_and_reference_bank_sha256': sha256(bank_path),
        'original_results_sha256': cohort['original_results_sha256'],
        'recovery_sha256': cohort['recovery_sha256'], 'protocol_sha256': cohort['protocol_sha256'],
        'limitations': ['Original OAR workers failed during manifest serialization.',
                        'Episode keys and bank hashes reconstructed after failure without independent attestation.',
                        'Cached decision-bank replay does not measure live simulator time.',
                        'CORA H3 was assumed; original proposals are conditional, not deployment certificates.'],
        'records': records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--reconstructed-root', type=Path, required=True)
    parser.add_argument('--original-results', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run-seed', type=int, required=True)
    parser.add_argument('--context', choices=('forecast_day', 'open_season'))
    parser.add_argument('--seed', type=int, nargs='+', help='Optional explicit pilot units; omitted runs cohort')
    parser.add_argument('--methods', nargs='+', choices=METHOD_NAMES, default=list(METHOD_NAMES))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Refusing to overwrite an existing output')
    cohort = load_cohort(args.protocol, args.reconstructed_root, args.original_results)
    protected = [Path(cohort['reconstructed_root']), Path(cohort['original_results_path']).parent,
                 Path(cohort['protocol_path']).parent]
    for _, seed in cohort['identities']:
        bank = (Path(cohort['reconstructed_root']) / 'units' / str(seed) / 'banks.npz').resolve()
        protected.append(bank.parent)
        protected.extend(parent for parent in bank.parents if parent.name == 'retrieved')
    if any(args.output.resolve().is_relative_to(root) for root in protected):
        raise ValueError('Output cannot be placed in archived input directories')
    identities = [(c, s) for c, s in cohort['identities']
                  if (args.context is None or c == args.context) and (args.seed is None or s in args.seed)]
    if not identities or (args.seed is not None and set(args.seed) != {s for _, s in identities}):
        raise ValueError('Requested seed selection is empty or not in the requested context')
    args.output.mkdir(parents=True, exist_ok=False)
    units_dir = args.output / 'units'
    units_dir.mkdir()
    outcomes = []
    for context, seed in identities:
        try:
            result = run_unit(cohort, context, seed, run_seed=args.run_seed, methods=args.methods)
            path = units_dir / f'{context}-{seed}.json'
            with path.open('x') as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
                stream.write('\n')
            status = 'ok' if all(row['status'] == 'ok' for row in result['records']) else 'method_failed'
            outcomes.append({'context': context, 'seed': seed, 'status': status, 'path': str(path), 'sha256': sha256(path)})
        except Exception as error:
            outcomes.append({'context': context, 'seed': seed, 'status': 'unit_failed',
                             'exception_type': type(error).__name__, 'message': str(error)})
        print(json.dumps(outcomes[-1]), flush=True)
    summary = {'format': 'cora-retrospective-brasier-external-campaign-v1',
               'scope': 'post-hoc, reconstructed metadata, existing CORA selections unchanged',
               'protocol_sha256': cohort['protocol_sha256'], 'original_results_sha256': cohort['original_results_sha256'],
               'recovery_sha256': cohort['recovery_sha256'], 'run_seed': args.run_seed,
               'source_sha256': {str(p.relative_to(Path(__file__).resolve().parents[1])): sha256(p)
                   for p in (Path(__file__).resolve(),
                             Path(__file__).resolve().parents[1] / 'src/cora/benchmarks/organization_rl.py',
                             Path(__file__).resolve().parents[1] / 'src/cora/benchmarks/conservative_linear.py',
                             Path(__file__).resolve().parents[1] / 'src/cora/reconfiguration/retrospective_baselines.py')},
               'methods': args.methods, 'planned': len(identities), 'results': outcomes}
    with (args.output / 'manifest.json').open('x') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write('\n')
    if any(row['status'] != 'ok' for row in outcomes):
        raise SystemExit(1)


if __name__ == '__main__':
    main()

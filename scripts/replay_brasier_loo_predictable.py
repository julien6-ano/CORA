"""Post-hoc leave-one-territory-out sensitivity on BRASIER pilot banks.

Each candidate eta is the maximum H3 score upper bound among the other three
territories in the same context. Three calibration territories cannot yield
96% split-conformal coverage. No result authorizes a deployment.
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
from cora.reconfiguration.paired_affine import paired_affine_intervals
from cora.reconfiguration.predictable_paired_affine import predictable_paired_affine_intervals
from cora.reconfiguration.paired_concentration import paired_intervals


CALIBRATION_METHODS = ('bernstein', 'predictable')
DECISION_METHODS = ('bernstein', 'predictable')
REFERENCE_RISK, DECISION_RISK, EVALUATION_RISK = .01, .04, .01


def leave_one_out_eta(scores, target_context, target_seed, method):
    """Use exactly three distinct other territories, never the target."""
    if method not in CALIBRATION_METHODS:
        raise ValueError('unsupported H3 method')
    keys = [(row['context'], row['scene_seed']) for row in scores]
    if len(set(keys)) != len(keys) or (target_context, target_seed) not in keys:
        raise ValueError('duplicate scores or missing evaluated territory')
    peers = [row for row in scores if row['context'] == target_context and row['scene_seed'] != target_seed]
    if len(peers) != 3 or any(row['status'] != 'ok' for row in peers):
        raise ValueError('three successful distinct calibration territories are required')
    values = [row[method]['upper'] for row in peers]
    if any(not isinstance(value, (float, int)) or not np.isfinite(value) or value < 0 for value in values):
        raise ValueError('invalid calibration score')
    return float(max(values)), [row['scene_seed'] for row in peers]


def propose(catalogue, manifest, observations, experiment_ids, eta, method, delta):
    """Evaluate one numeric proposal under a caller-supplied diagnostic eta."""
    ids = list(map(int, experiment_ids))
    if (catalogue['baseline'] != manifest['baseline'] or ids != manifest['experiment_ids']
            or ids != catalogue['experiments']):
        raise ValueError('observation identities disagree with frozen catalogue')
    args = (catalogue['features'], ids, observations, catalogue['costs'], eta)
    kwargs = dict(baseline=catalogue['baseline'], targets=catalogue['targets'], delta=delta)
    if method == 'bernstein':
        result = paired_affine_intervals(*args, **kwargs, method='bernstein')
    elif method == 'predictable':
        result = predictable_paired_affine_intervals(*args, **kwargs)
    else:
        raise ValueError('unsupported decision method')
    index = result['suggested_index']
    selected = next(row for row in result['intervals'] if row['target'] == index)
    untested = [row for row in result['intervals'] if row['identifiable'] and row['target'] not in ids]
    best_untested = max((float(row['lower']) for row in untested), default=None)
    return {'proposed_index': index, 'retains_status_quo': index == catalogue['baseline'],
            'untested': index not in ids, 'lower': float(selected['lower']),
            'bias_amplification': float(selected['bias_amplification']),
            'best_untested_lower': best_untested,
            'positive_untested_count': sum(row['lower'] > 0 for row in untested),
            'adoption_authorized': False}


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
    scenes = {(c, s) for c, seeds in SEEDS.items() for s in seeds}
    if len(table) != len(items) or set(table) != scenes:
        raise ValueError('Reconstructed catalogues do not cover expected territories')
    ref_delta = REFERENCE_RISK / (len(CALIBRATION_METHODS) * len(scenes))
    decision_delta = DECISION_RISK / (len(CALIBRATION_METHODS) * len(DECISION_METHODS) * len(scenes))
    evaluation_delta = EVALUATION_RISK / len(scenes)
    score_rows = []
    for context, seed in sorted(scenes):
        folder = root / 'units' / str(seed)
        manifest_path = folder / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        bank = folder / 'prefix-4096.npz'
        row = {'context': context, 'scene_seed': seed, 'input_sha256': sha(bank),
               'manifest_sha256': sha(manifest_path)}
        try:
            catalogue = table[(context, seed)]
            with np.load(bank, allow_pickle=False) as data:
                refs = np.asarray(data['reference_normalized_return'])
                ref_ids = list(map(int, data['reference_indices']))
            features = np.asarray(catalogue['features'])
            if (catalogue['baseline'] != manifest['baseline'] or ref_ids != list(range(len(features)))
                    or refs.shape != (len(features), 4096)):
                raise ValueError('reference catalogue or episode count mismatch')
            for method in CALIBRATION_METHODS:
                score = paired_minimax_residual_bounds(features, refs, catalogue['baseline'], ref_delta, method)
                row[method] = {key: score[key] for key in ('lower', 'upper', 'point', 'numerical_tolerance')}
            row['status'] = 'ok'
        except Exception as error:
            row.update(status='failed', exception_type=type(error).__name__, error=str(error))
        score_rows.append(row)

    decisions = []
    for context, seed in sorted(scenes):
        folder = root / 'units' / str(seed)
        manifest = json.loads((folder / 'manifest.json').read_text())
        bank = folder / 'prefix-4096.npz'
        for calibration_method in CALIBRATION_METHODS:
            for decision_method in DECISION_METHODS:
                row = {'context': context, 'scene_seed': seed, 'calibration_method': calibration_method,
                       'decision_method': decision_method, 'input_sha256': sha(bank)}
                try:
                    eta, peers = leave_one_out_eta(score_rows, context, seed, calibration_method)
                    with np.load(bank, allow_pickle=False) as data:
                        observations = np.asarray(data['observations_normalized_return'])
                        ids = np.asarray(data['observations_indices'])
                    if observations.shape != (len(ids), 4096):
                        raise ValueError('observation bank episode count mismatch')
                    proposal = propose(table[(context, seed)], manifest, observations, ids, eta,
                                       decision_method, decision_delta)
                    # Reference outcomes are loaded only after the proposal;
                    # they are never passed to the selector. The scene's own
                    # reference was excluded from its leave-one-out eta.
                    with np.load(bank, allow_pickle=False) as data:
                        references = np.asarray(data['reference_normalized_return'])
                        ref_ids = list(map(int, data['reference_indices']))
                    if ref_ids != list(range(len(table[(context, seed)]['features']))):
                        raise ValueError('evaluation reference catalogue mismatch')
                    target = proposal['proposed_index']
                    base = table[(context, seed)]['baseline']
                    if target == base:
                        ref_gain = ref_lower = ref_upper = 0.
                    else:
                        ref = paired_intervals(references, base, evaluation_delta, 'bernstein')
                        row_index = list(map(int, ref['indices'])).index(target)
                        cost = float(table[(context, seed)]['costs'][target])
                        ref_gain = float(ref['mean'][row_index]) - cost
                        ref_lower = float(ref['lower'][row_index]) - cost
                        ref_upper = float(ref['upper'][row_index]) - cost
                    proposal.update(reference_point_net_gain=ref_gain,
                                    reference_lower_net_gain=ref_lower,
                                    reference_upper_net_gain=ref_upper)
                    row.update(status='ok', eta=eta, calibration_scene_seeds=peers, **proposal)
                except Exception as error:
                    row.update(status='failed', exception_type=type(error).__name__, error=str(error))
                decisions.append(row)
    return {'format': 'cora-brasier-loo-predictable-development-v1',
            'scope': ('Post-hoc leave-one-territory-out sensitivity on development banks. '
                      'The reference catalogue is privileged and unavailable to the decision selector. '
                      'The method choices, risks and 4096 prefix were selected after the pilot had '
                      'been inspected. No simulator was run; no deployment or per-scene H3 guarantee '
                      'is established.'),
            'h3_scope': ('Each eta is the maximum upper score on exactly three other territories in the '
                         'same context. Three territories cannot support 96% split-conformal calibration; '
                         'this is not a guarantee for the held-out territory.'),
            'risk_scope': ('Reference risk .01 is split across two H3 methods and eight territories; '
                           'decision-noise risk .04 is split across four method combinations and eight '
                           'territories. Each call unions its target contrasts. An additional .01 is '
                           'allocated across eight evaluation-reference banks, each simultaneously '
                           'covering its target contrasts. These do not cover H3 on the held-out scene, '
                           'model assumptions, post-hoc method choice or numerical error.'),
            'assumptions': ('[0,1] return support, scene-conditional paired episode assumptions, '
                            'correct source identity and costs, and LP accuracy are not verified.'),
            'reference_delta_per_scene_method': ref_delta, 'decision_delta_per_scene_variant': decision_delta,
            'evaluation_reference_delta_per_scene': evaluation_delta,
            'episodes_per_organization': 4096, 'rollout_horizon': 120,
            'score_rows': score_rows, 'decisions': decisions,
            'score_failures': sum(row['status'] != 'ok' for row in score_rows),
            'decision_failures': sum(row['status'] != 'ok' for row in decisions)}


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
    names = ('paired_h3.py', 'paired_concentration.py', 'predictable_paired_confidence.py',
             'marginal_h3.py', 'paired_affine.py', 'predictable_paired_affine.py', 'box_reconstruction.py')
    paths = [Path(__file__), repository / 'scripts/replay_brasier_predictable_affine.py',
             repository / 'scripts/replay_brasier_paired_bound_net.py',
             repository / 'scripts/audit_brasier_precision_prefix_pilot.py',
             repository / 'scripts/run_brasier_precision_prefix_pilot.py']
    paths.extend(repository / 'src/cora/reconfiguration' / name for name in names)
    source_before = {path.name: sha(path) for path in paths}
    state_path = args.archive_root / 'state.json'
    state_bytes = state_path.read_bytes()
    state = json.loads(state_bytes)
    snapshot = args.archive_root / 'snapshot.tar.gz'
    catalogues = reconstruct_catalogues(snapshot, state)
    report = replay(args.archive_root / 'retrieved', catalogues)
    if ({path.name: sha(path) for path in paths} != source_before
            or state_path.read_bytes() != state_bytes or sha(snapshot) != state['snapshot_sha256']):
        raise ValueError('Sources or frozen snapshot changed during the replay')
    report.update(snapshot_sha256=state['snapshot_sha256'],
                  reconstructed_runtime={k: catalogues[k] for k in ('python', 'jax', 'numpy')},
                  analysis_runtime={'python': sys.version, 'numpy': np.__version__, 'scipy': scipy.__version__},
                  code_fingerprints_scope='Named source files only, not a complete binary environment.',
                  source_sha256=source_before)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f"Scores failed: {report['score_failures']}; decisions failed: {report['decision_failures']}.")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Post-hoc selected-proposal calibration on historical BRASIER banks.

No new episode or deployment. The rule, split, risks and bet were selected
after related data were examined; the result is not confirmatory.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import glob
import hashlib
import json
from pathlib import Path

import numpy as np

from cora.reconfiguration.fixed_bet_h3 import fixed_bet_paired_intervals
from cora.reconfiguration.marginal_policy_certificate import (
    ProposalObservation, apply_marginal_policy, calibrate_marginal_policy,
)


ROOT = Path(__file__).resolve().parents[1]
CONTEXTS = ('forecast_day', 'open_season')
ALPHA_RANK, ALPHA_REFERENCE, BET, PREFIX = .04, .01, .99, 64


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_scene(path, context, seed):
    """Reconstruct the archived proposal before reading its reference rows."""
    scene = json.loads(path.read_text())
    result_path, bank_path = path.parent/'result.json', path.parent/'raw_banks.npz'
    result = json.loads(result_path.read_text())
    if scene['context'] != context or int(scene['scene_seed']) != seed or scene['metadata']['access'] != 'full':
        raise ValueError('unexpected scene or access condition')
    if sha(bank_path) != scene['metadata']['raw_banks_sha256']:
        raise ValueError('bank digest differs from scene metadata')
    e, baseline, targets = scene['experiments'], scene['baseline'], scene['targets']
    x = np.asarray(scene['features'], float)
    means, costs = np.asarray(scene['means'], float), np.asarray(scene['costs'], float)
    rows = result['selection']['affine']['intervals']
    if (len(e) != 11 or len(set(e)) != len(e) or baseline not in e or baseline not in targets
            or x.shape[0] != len(costs) or means.shape != (len(e),)
            or any(i not in scene['accessible'] for i in e) or not np.isfinite(means).all()):
        raise ValueError('invalid fixed decision data')
    row_by_target = {row['target']: row for row in rows if row['identifiable']}
    if len(row_by_target) != len([r for r in rows if r['identifiable']]):
        raise ValueError('duplicate identifiable targets')
    for target, row in row_by_target.items():
        a = np.asarray(row['weights'], float)
        if (target not in targets or a.shape != means.shape or not np.isfinite(a).all()
                or not np.allclose(x[e].T@a, x[target]-x[baseline], rtol=0., atol=1e-7)
                or not np.isclose(float(a@means)-costs[target], row['center'], rtol=0., atol=1e-8)):
            raise ValueError('saved center is inconsistent with decision data')
    best = max(row['center'] for row in row_by_target.values())
    maximizers = [target for target, row in row_by_target.items() if row['center'] >= best - 1e-8]
    selected = baseline if baseline in maximizers else min(maximizers)
    if selected != result['selection']['methods']['point_estimate']:
        raise ValueError('saved proposal disagrees with decision-only score ordering')
    prediction = row_by_target[selected]['center']
    dkeys, rkeys = tuple(scene['seeds']['observations']), tuple(scene['seeds']['reference'])
    if len(dkeys) != PREFIX or len(rkeys) != PREFIX or len(set(dkeys)) != PREFIX or len(set(rkeys)) != PREFIX:
        raise ValueError('unexpected declared episode key banks')
    with np.load(bank_path, allow_pickle=False) as bank:
        observations = np.asarray(bank['observations_normalized_return'], float)
        if (not np.array_equal(bank['observations_indices'], e) or observations.shape != (11, PREFIX)
                or not np.allclose(observations.mean(axis=1), means, rtol=0., atol=1e-10)):
            raise ValueError('decision bank differs from saved means')
        refs = np.asarray(bank['reference_normalized_return'], float)
        if (refs.shape != (len(costs), PREFIX)
                or not np.array_equal(bank['reference_indices'], np.arange(len(costs)))):
            raise ValueError('reference bank has unexpected shape')
        pair = None if selected == baseline else np.array(refs[[baseline, selected]])
    row = ProposalObservation(str(seed), selected, baseline, prediction, float(costs[selected]),
                              dkeys*len(e), () if pair is None else rkeys, pair)
    return row, {'scene_sha256': sha(path), 'result_sha256': sha(result_path), 'bank_sha256': sha(bank_path),
                 'selected_was_tested': selected in e}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    if any(output.is_relative_to(ROOT / p) for p in ('outputs', 'imports')):
        raise ValueError('historical evidence is read-only')
    previous = ROOT/'experiments/brasier_fixed_bet_h3_archive_20261212_v2/report.json'
    split = json.loads(previous.read_text())
    calids, heldids = split['calibration_ids'], split['test_ids']
    pattern = str(ROOT/'outputs/prospective_grid5000/cora-prospective-final-*/remote/output/brasier/*/*/full/scene.json')
    files = {}
    for path in map(Path, glob.glob(pattern)):
        scene = json.loads(path.read_text())
        key = (scene['context'], int(scene['scene_seed']))
        if key in files:
            raise ValueError('duplicate archived scene')
        files[key] = path
    if set(files) != {(c, int(seed)) for c in CONTEXTS for seed in calids+heldids}:
        raise ValueError('archive differs from fixed split')
    sources = ['scripts/analyze_marginal_proposal_archive.py',
               'src/cora/reconfiguration/marginal_policy_certificate.py',
               'src/cora/reconfiguration/fixed_bet_h3.py']
    source_hashes = {p: sha(ROOT/p) for p in sources}
    # This digest identifies a description, not pre-data commitment.
    policy_digest = hashlib.sha256(b'archived point-estimate rule, fixed probes, full access').hexdigest()
    summaries, records = {}, []
    for context in CONTEXTS:
        pairs = {int(seed): read_scene(files[context, int(seed)], context, int(seed))
                 for seed in calids+heldids}
        cal = calibrate_marginal_policy([pairs[int(seed)][0] for seed in calids],
             policy_digest=policy_digest, alpha_rank=ALPHA_RANK, alpha_reference=ALPHA_REFERENCE,
             reference_horizon=PREFIX, fixed_bet=BET)
        held = []
        for seed in heldids:
            row, metadata = pairs[int(seed)]
            decision = apply_marginal_policy(cal, replace(row, reference_keys=(), paired_reference_returns=None),
                                             policy_digest=policy_digest)
            # Holdout references are never used to set q or choose a target.
            if row.target != row.baseline:
                ci = fixed_bet_paired_intervals(row.paired_reference_returns, 0,
                     ALPHA_REFERENCE/(len(CONTEXTS)*len(heldids)), BET)
                reference_interval = [float(ci['lower'][0])-row.target_cost,
                                      float(ci['upper'][0])-row.target_cost]
            else:
                reference_interval = [0., 0.]
            held.append({'seed': int(seed), 'proposal': row.target, 'baseline': row.baseline,
                         'predicted_net_gain': row.predicted_net_gain, 'result': decision,
                         'holdout_reference_interval': reference_interval, **metadata})
        scores = list(cal.upper_scores)
        summaries[context] = {'calibration_scenes': len(calids), 'holdout_scenes': len(heldids),
                              'rank': cal.rank, 'threshold': cal.threshold,
                              'score_min': float(min(scores)), 'score_median': float(np.median(scores)),
                              'decision_episodes_calibration': cal.decision_organization_episodes,
                              'reference_episodes_calibration': cal.reference_organization_episodes,
                              'nonbaseline_calibration_proposals': sum(pairs[int(s)][0].target != pairs[int(s)][0].baseline for s in calids),
                              'conditional_proposals_holdout': sum(r['result']['status']=='conditional_proposal' for r in held),
                              'status_quo_or_abstentions_holdout': sum(r['result']['selected']==r['baseline'] for r in held),
                              'holdout_reference_intervals_straddle_zero': sum(r['holdout_reference_interval'][0] <= 0 <= r['holdout_reference_interval'][1] for r in held)}
        calibration_rows = []
        for seed, score in zip(calids, scores):
            row, metadata = pairs[int(seed)]
            calibration_rows.append({'seed': int(seed), 'proposal': row.target, 'baseline': row.baseline,
                'predicted_net_gain': row.predicted_net_gain, 'target_cost': row.target_cost,
                'upper_score': score, **metadata})
        records.append({'context': context, 'calibration': calibration_rows, 'holdout': held})
    if {p: sha(ROOT/p) for p in sources} != source_hashes:
        raise ValueError('analysis sources changed during replay')
    report = {'status': 'complete', 'scope': ('post-hoc feasibility diagnostic, not prospective validation; '
              'policy, split, bet and risks were selected after related data; only marginal joint risk '
              'under exchangeability, conditional return law and support assumptions'),
              'policy': 'archived full-access point-estimate selector', 'policy_digest_is_attestation': False,
              'alpha_rank': ALPHA_RANK, 'alpha_reference_per_future_scene': ALPHA_REFERENCE,
              'fixed_bet': BET, 'reference_pairs_per_nonbaseline_proposal': PREFIX,
              'previous_split_sha256': sha(previous), 'sources_sha256': source_hashes,
              'summary': summaries, 'records': records, 'adoption_authorized': False,
              'limitations': ('archived banks contain no per-organization keys; metadata is not independent '
              'proof of pairing, independence or physical support; bootstrap/coverage not asserted; '
              'preparation, runtime, oracle and test scene costs are not a full budget')}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()

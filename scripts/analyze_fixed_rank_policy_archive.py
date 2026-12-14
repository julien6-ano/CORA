#!/usr/bin/env python3
"""Post-hoc risk-allocation diagnostic on archived BRASIER proposals.

No simulation or deployment occurs. Compare three prespecified mathematical
rules on the same archived data; all choices here were made after inspection.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from fractions import Fraction
import glob
import hashlib
import json
import math
from pathlib import Path

try:
    from .analyze_marginal_proposal_archive import ROOT, CONTEXTS, read_scene, sha
except ImportError:
    from analyze_marginal_proposal_archive import ROOT, CONTEXTS, read_scene, sha

from cora.reconfiguration.marginal_policy_certificate import apply_marginal_policy, calibrate_marginal_policy
from cora.reconfiguration.one_sided_policy_certificate import (
    apply_one_sided_policy, apply_prepared_one_sided_policy,
    calibrate_one_sided_policy, prepare_fixed_rank_policy,
)


PREVIOUS = ROOT/'experiments/brasier_marginal_proposal_posthoc_20261212_v2/report.json'
PREVIOUS_SHA = '0c8c660c5dfabfffa16cdad1c1a861ec695b996df4caefb2085f8f1589abf3df'


def compare_context(cal_rows, held_rows, *, policy_digest):
    """Use identical proposals and paired references, with declared risks."""
    kwargs = dict(policy_digest=policy_digest, alpha_rank=.04, alpha_reference=.01,
                  reference_horizon=64, fixed_bet=.99)
    original = calibrate_marginal_policy(cal_rows, **kwargs)
    same_beta = calibrate_one_sided_policy(cal_rows, **kwargs)
    reallocated = prepare_fixed_rank_policy(cal_rows, policy_digest=policy_digest,
                                            rank=67, total_risk=.05,
                                            reference_horizon=64, fixed_bet=.99)
    if reallocated.calibration is None:
        raise ValueError(f'fixed-rank calibration failed: {reallocated.error_type}')
    fixed = reallocated.calibration
    qs = [original.threshold, same_beta.underlying.threshold, fixed.underlying.threshold]
    if (original.rank != 67 or same_beta.underlying.rank != 67 or fixed.underlying.rank != 67
            or not all(math.isfinite(q) for q in qs)
            or qs[1] > qs[0] + 1e-12 or qs[2] > qs[1] + 1e-12):
        raise ValueError('unexpected rank or threshold ordering')
    if Fraction(fixed.marginal_failure_exact) > Fraction(1, 20):
        raise ValueError('exact risk exceeds the declared target')
    for candidate in (same_beta.underlying, fixed.underlying):
        if (candidate.decision_organization_episodes != original.decision_organization_episodes
                or candidate.reference_organization_episodes != original.reference_organization_episodes):
            raise ValueError('calibration data costs differ')
    held = []
    for row in held_rows:
        proposal = replace(row, reference_keys=(), paired_reference_returns=None)
        results = {
            'two_sided': apply_marginal_policy(original, proposal, policy_digest=policy_digest),
            'one_sided_same_beta': apply_one_sided_policy(same_beta, proposal, policy_digest=policy_digest),
            'one_sided_fixed_rank': apply_prepared_one_sided_policy(reallocated, proposal, policy_digest=policy_digest),
        }
        selected = [r['status'] == 'conditional_proposal' for r in results.values()]
        if selected[0] > selected[1] or selected[1] > selected[2]:
            raise ValueError('nested thresholds unexpectedly lost a proposal')
        held.append({'seed': row.scene_id, 'proposal': int(row.target), 'baseline': int(row.baseline),
                     'predicted_net_gain': row.predicted_net_gain, 'results': results})
    names = ('two_sided', 'one_sided_same_beta', 'one_sided_fixed_rank')
    return {'calibration_scenes': len(cal_rows), 'holdout_scenes': len(held_rows),
            'rank': 67, 'thresholds': dict(zip(names, qs)),
            'rank_risk_exact': fixed.rank_failure_exact,
            'reallocated_beta': fixed.alpha_reference_one_sided,
            'reallocated_total_risk_exact': fixed.marginal_failure_exact,
            'reallocated_total_risk_upper_float': fixed.marginal_failure_bound,
            'original_rank_plus_lower_tail_exact': str(Fraction(2, 69) + Fraction.from_float(.01)/2),
            'same_beta_one_sided_rank_plus_beta_exact': str(Fraction(2, 69) + Fraction.from_float(.01)),
            'original_nominal_rank_plus_beta_upper': .05,
            'decision_episodes_calibration': original.decision_organization_episodes,
            'reference_episodes_calibration': original.reference_organization_episodes,
            'positive_proposals': {name: sum(r['results'][name]['status'] == 'conditional_proposal' for r in held)
                                   for name in names},
            'calibration_scores': {'two_sided': list(original.upper_scores),
                                   'one_sided_same_beta': list(same_beta.underlying.upper_scores),
                                   'one_sided_fixed_rank': list(fixed.underlying.upper_scores)},
            'holdout': held}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    if any(output.is_relative_to(ROOT/p) for p in ('outputs', 'imports')):
        raise ValueError('historical evidence is read-only')
    if sha(PREVIOUS) != PREVIOUS_SHA:
        raise ValueError('previous archive report differs from pinned data')
    previous = json.loads(PREVIOUS.read_text())
    sources = ['scripts/analyze_fixed_rank_policy_archive.py',
               'scripts/analyze_marginal_proposal_archive.py',
               'src/cora/reconfiguration/marginal_policy_certificate.py',
               'src/cora/reconfiguration/one_sided_policy_certificate.py',
               'src/cora/reconfiguration/fixed_bet_h3.py']
    hashes = {p: sha(ROOT/p) for p in sources}
    if any(sha(ROOT/p) != digest for p, digest in previous['sources_sha256'].items()):
        raise ValueError('earlier analysis sources differ from the pinned report')
    files = {}
    pattern = str(ROOT/'outputs/prospective_grid5000/cora-prospective-final-*/remote/output/brasier/*/*/full/scene.json')
    for path in map(Path, glob.glob(pattern)):
        scene = json.loads(path.read_text())
        key = (scene['context'], int(scene['scene_seed']))
        if key in files:
            raise ValueError('duplicate archived scene')
        files[key] = path
    digest = hashlib.sha256(b'archived point-estimate rule, fixed probes, full access').hexdigest()
    summaries = {}
    for context in CONTEXTS:
        group = next(r for r in previous['records'] if r['context'] == context)
        calids = [r['seed'] for r in group['calibration']]
        heldids = [r['seed'] for r in group['holdout']]
        if len(set(calids)) != 68 or len(set(heldids)) != 18 or set(calids) & set(heldids):
            raise ValueError('invalid calibration and holdout split')
        rows = {}
        for saved in group['calibration'] + group['holdout']:
            seed = int(saved['seed'])
            row, metadata = read_scene(files[context, seed], context, seed)
            if any(metadata[name] != saved[name] for name in ('scene_sha256', 'result_sha256', 'bank_sha256')):
                raise ValueError('archived scene differs from previously audited evidence')
            rows[seed] = row
        summary = compare_context([rows[int(s)] for s in calids], [rows[int(s)] for s in heldids],
                                  policy_digest=digest)
        if not math.isclose(summary['thresholds']['two_sided'], previous['summary'][context]['threshold'],
                            rel_tol=0., abs_tol=1e-14):
            raise ValueError('prior threshold is not reproduced')
        summaries[context] = summary
    if any(sha(ROOT/p) != digest for p, digest in hashes.items()):
        raise ValueError('analysis sources changed during replay')
    report = {'status': 'complete', 'previous_report_sha256': PREVIOUS_SHA,
              'source_sha256': hashes, 'summary': summaries, 'nominal_marginal_risk': .05,
              'scope': ('Post-hoc diagnostic only; policy, rank, bet and risk allocation were chosen '
                        'after related data were examined. The original two-sided interval at total '
                        'reference risk .01 spends .005 on its lower side; the one-sided interval spends '
                        '.01 on that side. The fixed-rank allocation spends still more reference risk. '
                        'All three have nominal bound <= .05, but their theoretical risk upper bounds '
                        'differ; the actual risks are not measured. '
                        'All methods need exchangeability, fixed rule, paired conditional means and '
                        'bounded support. Physical support, pairing, provenance, arithmetic, full cost '
                        'and deployment validity are not established.'), 'adoption_authorized': False}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps({context: {k: v for k, v in summary.items()
                               if k not in ('calibration_scores', 'holdout')}
                      for context, summary in summaries.items()}, indent=2))


if __name__ == '__main__':
    main()

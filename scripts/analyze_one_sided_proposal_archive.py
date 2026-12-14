#!/usr/bin/env python3
"""Post-hoc one-sided selected-proposal bounds on historical BRASIER banks.

No simulation or deployment is performed. The risk, bet and method were
examined after related data; the resulting comparison is descriptive only.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import glob
import hashlib
import json
import math
from pathlib import Path

try:
    from .analyze_marginal_proposal_archive import ROOT, CONTEXTS, read_scene, sha
except ImportError:
    from analyze_marginal_proposal_archive import ROOT, CONTEXTS, read_scene, sha

from cora.reconfiguration.marginal_policy_certificate import (
    apply_marginal_policy, calibrate_marginal_policy,
)
from cora.reconfiguration.one_sided_policy_certificate import (
    apply_one_sided_policy, calibrate_one_sided_policy,
)


PREVIOUS = ROOT/'experiments/brasier_marginal_proposal_posthoc_20261212_v2/report.json'
PREVIOUS_SHA = '0c8c660c5dfabfffa16cdad1c1a861ec695b996df4caefb2085f8f1589abf3df'


def compare_context(cal_rows, held_rows, *, policy_digest, alpha_rank, beta, episodes, bet):
    """Use identical selected proposals and reference banks for both rules."""
    common = dict(policy_digest=policy_digest, alpha_rank=alpha_rank,
                  alpha_reference=beta, reference_horizon=episodes, fixed_bet=bet)
    old = calibrate_marginal_policy(cal_rows, **common)
    new = calibrate_one_sided_policy(cal_rows, **common)
    if not (math.isfinite(old.threshold) and math.isfinite(new.underlying.threshold)):
        raise ValueError('This descriptive comparison requires finite ranks')
    if new.underlying.threshold > old.threshold + 1e-12:
        raise ValueError('One-sided threshold unexpectedly increased')
    decisions = []
    for row in held_rows:
        proposal = replace(row, reference_keys=(), paired_reference_returns=None)
        before = apply_marginal_policy(old, proposal, policy_digest=policy_digest)
        after = apply_one_sided_policy(new, proposal, policy_digest=policy_digest)
        if before['status'] == 'conditional_proposal' and after['status'] != 'conditional_proposal':
            raise ValueError('One-sided rule unexpectedly lost a proposal')
        decisions.append({'seed': row.scene_id, 'proposal': int(row.target), 'baseline': int(row.baseline),
                          'predicted_net_gain': row.predicted_net_gain,
                          'two_sided': before, 'one_sided': after})
    if (new.underlying.decision_organization_episodes != old.decision_organization_episodes
            or new.underlying.reference_organization_episodes != old.reference_organization_episodes):
        raise ValueError('The comparison must use identical calibration data')
    return {'calibration_scenes': len(cal_rows), 'holdout_scenes': len(held_rows),
            'rank': old.rank, 'two_sided_threshold': old.threshold,
            'one_sided_threshold': new.underlying.threshold,
            'reduction_fraction': (old.threshold-new.underlying.threshold)/old.threshold if old.threshold > 0 else None,
            'decision_episodes_calibration': old.decision_organization_episodes,
            'reference_episodes_calibration': old.reference_organization_episodes,
            'two_sided_proposals': sum(r['two_sided']['status'] == 'conditional_proposal' for r in decisions),
            'one_sided_proposals': sum(r['one_sided']['status'] == 'conditional_proposal' for r in decisions),
            'calibration_two_sided_scores': list(old.upper_scores),
            'calibration_one_sided_scores': list(new.underlying.upper_scores), 'holdout': decisions}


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
    sources = ['scripts/analyze_one_sided_proposal_archive.py',
               'scripts/analyze_marginal_proposal_archive.py',
               'src/cora/reconfiguration/marginal_policy_certificate.py',
               'src/cora/reconfiguration/one_sided_policy_certificate.py',
               'src/cora/reconfiguration/fixed_bet_h3.py']
    source_hashes = {p: sha(ROOT/p) for p in sources}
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
        records = {}
        for seed in calids+heldids:
            row, metadata = read_scene(files[context, int(seed)], context, int(seed))
            old = next(r for r in group['calibration']+group['holdout'] if r['seed'] == seed)
            for name in ('scene_sha256', 'result_sha256', 'bank_sha256'):
                if metadata[name] != old[name]:
                    raise ValueError('archived scene differs from previously audited evidence')
            records[int(seed)] = row
        summary = compare_context([records[int(s)] for s in calids], [records[int(s)] for s in heldids],
                                  policy_digest=digest, alpha_rank=.04, beta=.01, episodes=64, bet=.99)
        if not math.isclose(summary['two_sided_threshold'], previous['summary'][context]['threshold'],
                            rel_tol=0., abs_tol=1e-14):
            raise ValueError('prior threshold is not reproduced')
        summaries[context] = summary
    if any(sha(ROOT/p) != expected for p, expected in source_hashes.items()):
        raise ValueError('analysis sources changed during replay')
    report = {'status': 'complete', 'previous_report_sha256': PREVIOUS_SHA,
              'source_sha256': source_hashes, 'summary': summaries,
              'alpha_rank': .04, 'alpha_reference_one_sided': .01,
              'two_sided_interval_nominal_alpha_used_for_one_sided': .02,
              'scope': ('Post-hoc diagnostic on previously examined archives; no confidence claim from selection. '
                        'One-sided beta controls only the lower endpoint. Exchangeability, fixed policy, '
                        'paired conditional means and bounded support are assumptions. No raw-data, physical, '
                        'reachability, cost, arithmetic or provenance guarantee; no deployment authorized.'),
              'adoption_authorized': False}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps({context: {k: v for k, v in summary.items()
                               if not k.startswith('calibration_') and k != 'holdout'}
                      for context, summary in summaries.items()}, indent=2))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Post-hoc comparison of noisy-score and simultaneous-reference calibration.

No simulated trajectories or selectors are run.  The archived fixed-bet
analysis supplies the fixed split and the 18 held-out diagnostic intervals.
Results are exploratory, including any method or bet chosen after inspection.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from analyze_fixed_bet_h3_archive import (
    ALPHA_RANK, ALPHA_REFERENCES_PER_CONTEXT, CONTEXTS, METHODS, ROOT, _scene, sha,
)
from cora.reconfiguration.marginal_h3 import classify_test_score
from cora.reconfiguration.noisy_score_calibration import calibrate_noisy_upper_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    destination = args.output.resolve()
    if any(destination.is_relative_to(ROOT / p) for p in ('outputs', 'imports')):
        raise ValueError('output cannot be placed in protected evidence directories')
    if destination.exists():
        raise FileExistsError(destination)
    oldpath = ROOT / 'experiments/brasier_fixed_bet_h3_archive_20261212_v2/report.json'
    old = json.loads(oldpath.read_text())
    calids, testids = old['calibration_ids'], old['test_ids']
    files = {}
    pattern = str(ROOT / 'outputs/prospective_grid5000/cora-prospective-final-*/remote/output/brasier/*/*/full/scene.json')
    for path in map(Path, glob.glob(pattern)):
        scene = json.loads(path.read_text())
        key = scene['context'], int(scene['scene_seed'])
        if key in files:
            raise ValueError(f'duplicate scene {key}')
        files[key] = path
    if set(files) != {(c, int(seed)) for c in CONTEXTS for seed in calids + testids}:
        raise ValueError('incomplete archived BRASIER reference set')
    # Allocate .00125 per context equally between the two prespecified methods.
    # The new argument needs one future-bank error, not 68 simultaneous errors.
    delta = ALPHA_REFERENCES_PER_CONTEXT / len(METHODS)
    records, summary = [], {}
    for context in CONTEXTS:
        scene_records = [_scene(files[context, int(seed)], context, int(seed), delta) for seed in calids]
        if len({r['feature_signature'] for r in scene_records}) != 1:
            raise ValueError('catalog or features change inside a context')
        old_rows = [r for r in old['records'] if r['context'] == context and r['partition'] == 'test']
        if {int(r['seed']) for r in old_rows} != set(testids):
            raise ValueError('invalid held-out records')
        summary[context] = {}
        for method in METHODS:
            calibration = calibrate_noisy_upper_scores(
                list(map(str, calids)), [r['bounds'][method]['upper'] for r in scene_records], ALPHA_RANK, delta)
            classes = [classify_test_score(calibration.calibration, str(r['seed']), r['bounds'][method]) for r in old_rows]
            previous = old['summary'][context][method]['threshold']
            threshold = calibration.calibration.threshold
            summary[context][method] = {
                'rank': calibration.calibration.rank,
                'threshold': threshold,
                'previous_simultaneous_reference_threshold': previous,
                'relative_reduction': (previous - threshold) / previous,
                'marginal_failure_bound_for_one_fixed_method_and_context': calibration.marginal_failure_bound,
                'held_out_diagnostic_counts': {s: classes.count(s) for s in ('covered', 'violation', 'uncertain')},
            }
        records.extend(scene_records)
    sources = ('scripts/analyze_noisy_h3_scores_archive.py', 'scripts/analyze_fixed_bet_h3_archive.py',
               'src/cora/reconfiguration/noisy_score_calibration.py', 'src/cora/reconfiguration/fixed_bet_h3.py',
               'src/cora/reconfiguration/marginal_h3.py')
    report = {
        'status': 'complete',
        'scope': 'post-hoc illustration; no confirmatory guarantee for this selected analysis or bet',
        'conditions': ('exchangeability of complete scene and reference-bank pairs including the hypothetical '
                       'future bank, same catalog, horizon and fixed method; bounded returns and valid fixed-bet '
                       'conditional means; numerical LP/bisection not formally certified'),
        'method_selection': ('methods compared descriptively, not selected for a claimed guarantee; '
                             'simultaneous claims require correcting conformal rank risk too'),
        'alpha_rank_per_method_context': ALPHA_RANK, 'alpha_reference_per_method_context': delta,
        'future_reference_bank_is_observed': False,
        'calibration_cost': '68 full 36-organization catalogs per context at 64 paired episodes per organization',
        'held_out_cost': '18 full catalogs per context, separate diagnostic only, tighter simultaneous intervals',
        'held_out_caution': 'uncertain is neither coverage nor violation; 18 scenes do not establish marginal coverage',
        'calibration_ids': calids, 'test_ids': testids, 'sources': {p: sha(ROOT / p) for p in sources},
        'previous_report_sha256': sha(oldpath), 'summary': summary, 'records': records,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

"""Audit archived JaxNav lower bounds against every admissible tested target.

This post-hoc check runs no simulator and does not establish H3 or a numerical
certificate. The data are the previously analysed fixed-design cohorts.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

try:
    from .replay_jaxnav_bandit_budgets import CONTEXTS, ROOT, load_inputs, sha
    from .analyze_jaxnav_amortized_baseline import _checked_file, _read_unit, read_json
except ImportError:
    from replay_jaxnav_bandit_budgets import CONTEXTS, ROOT, load_inputs, sha
    from analyze_jaxnav_amortized_baseline import _checked_file, _read_unit, read_json


TOL = 1e-8


def inspect_view(view, plan, values, costs):
    """Check one archived compatible-set decision and all tested competitors."""
    x = view['selection']
    target, baseline = x['conditioned'], plan['baseline']
    e, t = view['experiments'], plan['targets']
    values, costs = np.asarray(values, float), np.asarray(costs, float)
    if (values.shape != costs.shape or values.ndim != 1 or not np.isfinite(values).all()
            or not np.isfinite(costs).all() or np.any(costs < 0)
            or baseline not in e or baseline not in t or target not in t
            or x['conditioned_status'] != 'feasible' or x['affine'] != target
            or x['authorized'] is not False or any(float(r) != 0. for r in view['radii'])):
        raise ValueError('invalid fixed-design scene or proposal')
    rows = x['intervals']
    by_target = {r['target']: r for r in rows}
    if len(by_target) != len(rows) or set(by_target) != set(t):
        raise ValueError('missing or duplicated target intervals')
    def endpoints(i):
        row = by_target[i]
        lo, hi = row.get('lower'), row.get('upper')
        if (row.get('status') != 'feasible' or isinstance(lo, bool) or isinstance(hi, bool)
                or not isinstance(lo, (float, int)) or not isinstance(hi, (float, int))
                or not math.isfinite(lo) or not math.isfinite(hi) or lo > hi + TOL):
            raise ValueError('nonfinite or infeasible interval')
        if i != baseline:
            for side in ('lower_diagnostics', 'upper_diagnostics'):
                if row.get(side, {}).get('numerical_checks_passed') is not True:
                    raise ValueError('interval lacks archived numerical checks')
        return float(lo), float(hi)
    for i in t:
        endpoints(i)
    tested = sorted(set(e) & set(t))
    if not tested or len(e) != len(set(e)):
        raise ValueError('invalid tested competitors')
    true_net = values - values[baseline] - costs
    for i in tested:
        lo, hi = endpoints(i)
        if not (math.isclose(lo, true_net[i], abs_tol=TOL, rel_tol=0.)
                and math.isclose(hi, true_net[i], abs_tol=TOL, rel_tol=0.)):
            raise ValueError('tested interval differs from its direct net gain')
    lo, hi = endpoints(target)
    best_tested = max(endpoints(i)[1] for i in tested)
    if lo + TOL < max(endpoints(i)[0] for i in t):
        raise ValueError('proposal does not maximize the archived lower bound')
    margin = lo - best_tested
    observed_margin = float(true_net[target] - max(true_net[i] for i in tested))
    return {'selected': target, 'selected_untested': target not in e,
            'target_lower': lo, 'target_upper': hi, 'best_tested_upper': best_tested,
            'bound_margin': margin, 'strict_over_all_tested': margin > TOL,
            'positive_lower': lo > TOL, 'observed_margin': observed_margin,
            'observed_beats_all_tested': observed_margin > TOL}


def summarize(rows):
    counts = Counter()
    margins = []
    for row in rows:
        counts['scenes'] += 1
        if row['selected_untested']:
            counts['untested_proposals'] += 1
            for key in ('strict_over_all_tested', 'positive_lower', 'observed_beats_all_tested'):
                counts[key] += bool(row[key])
            margins.append(row['bound_margin'])
    return {**{k: counts[k] for k in ('scenes', 'untested_proposals', 'strict_over_all_tested',
                                      'positive_lower', 'observed_beats_all_tested')},
            'minimum_untested_bound_margin': min(margins) if margins else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    dest = args.output.resolve()
    if dest.exists() or any(dest.is_relative_to(ROOT / p) for p in ('outputs', 'imports')):
        raise ValueError('output must be new and outside protected archives')
    prior, plans, units, _ = load_inputs()
    sources = [Path(__file__), ROOT / 'scripts/replay_jaxnav_bandit_budgets.py',
               ROOT / 'scripts/analyze_jaxnav_amortized_baseline.py']
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in sources}
    results = {}
    for cohort, folders in units.items():
        results[cohort] = {}
        for context in CONTEXTS:
            rows = []
            for seed, folder in sorted(folders.items()):
                scene = _read_unit(folder, seed, plans, check_decisions=True)[context]
                manifest = read_json(folder / 'manifest.json')
                source = _checked_file(folder, manifest, 'results.json')
                raw = read_json(source)
                view = raw[context]['views']['restricted']['decision']
                row = inspect_view(view, plans[context], scene['values'], scene['costs'])
                rows.append({'seed': seed, **row, 'result_sha256': sha(source),
                             'manifest_sha256': sha(folder / 'manifest.json')})
            results[cohort][context] = {'summary': summarize(rows), 'records': rows}
    if {str(p.relative_to(ROOT)): sha(p) for p in sources} != hashes:
        raise ValueError('analysis sources changed during replay')
    result = {'status': 'complete', 'analysis': 'post-hoc audit; no new simulator episode',
              'scope': ('Strict inequalities of archived numerical intervals, not a proof of H3, '
                        'floating-point arithmetic, physical transition costs or simultaneous coverage '
                        'across scenes. Each future-scene marginal H3 guarantee requires exchangeability; '
                        'it does not condition on selecting an untested target.'),
              'tolerance': TOL, 'sources_sha256': hashes,
              'final_seal_sha256': prior['final_seal_sha256'],
              'external_seal_sha256': prior['external_seal_sha256'], 'results': results}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps({c: {x: d['summary'] for x, d in v.items()} for c, v in results.items()}, indent=2))


if __name__ == '__main__':
    main()

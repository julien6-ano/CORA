"""Post-hoc JaxNav replay with no data-dependent structural calibration.

This analysis uses historical deterministic reference returns as hypothetical
decision feedback.  It compares a deliberately conservative support-only
CORA variant with previously archived bandit adaptations.  It does not rerun a
simulator, establish the support, prove provenance or compare total compute.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

try:
    from .replay_jaxnav_bandit_budgets import CONTEXTS, ROOT, _read_unit, load_inputs, paired_bootstrap, sha
except ImportError:  # Running the file directly places scripts/ on sys.path.
    from replay_jaxnav_bandit_budgets import CONTEXTS, ROOT, _read_unit, load_inputs, paired_bootstrap, sha


SUPPORT = (-1_000_000., 1_000_000.)
DECISION_BUDGET = 12
COMPARATORS = ('capped_rage', 'alieva_single_phase')


def support_only_selection(experiments, observations, costs, baseline, targets, support=SUPPORT):
    """Select the best tested target in the support-only compatible model.

    For a common support [L,U], the midpoint constant has residual at most
    (U-L)/2.  With the baseline and tested means exact, each untested target
    can have value L while the observations remain fixed.  Its valid lower
    net gain is therefore at most L-y0-cost <= 0.  Tested contrasts are exact,
    so a maximizer of the lower bound is the best tested organization. Ties
    favor the baseline, then the smallest index. This result is conditional
    on exact observations and common support and does not certify arithmetic.
    """
    e = list(experiments)
    y = np.asarray(observations, dtype=float)
    c = np.asarray(costs, dtype=float)
    t = list(targets)
    if (not e or len(set(e)) != len(e) or y.shape != (len(e),) or c.ndim != 1
            or any(type(i) is not int or i < 0 or i >= len(c) for i in e+t)
            or len(set(t)) != len(t) or baseline not in e or baseline not in t
            or not np.isfinite(y).all() or not np.isfinite(c[t]).all()
            or np.any(c[t] < 0) or c[baseline] != 0):
        raise ValueError('invalid observations, targets or nonnegative costs')
    lo, hi = map(float, support)
    if not np.isfinite([lo, hi]).all() or lo >= hi or np.any(y < lo) or np.any(y > hi):
        raise ValueError('observations must lie in the declared finite support')
    base_value = y[e.index(baseline)]
    scores = {i: float(v-base_value-c[i]) for i, v in zip(e, y) if i in t}
    if not scores:
        raise ValueError('no tested deployment target')
    best = max(scores.values())
    if scores[baseline] >= best - 1e-8:
        return baseline
    return min(i for i, score in scores.items() if score >= best - 1e-8)


def evaluate_view(plan, values, costs, archived, *, seed):
    """Replay a fixed index-only design and check archived comparator traces."""
    x = np.asarray(plan['features'], dtype=float)
    v, c = np.asarray(values, dtype=float), np.asarray(costs, dtype=float)
    accessible, targets, baseline = list(plan['accessible']), list(plan['targets']), plan['baseline']
    if (v.ndim != 1 or c.shape != v.shape or x.ndim != 2 or x.shape[0] != len(v)
            or not np.isfinite(v).all() or not np.isfinite(c).all()
            or not np.any(np.all(x == 1., axis=0)) or len(set(accessible)) != len(accessible)
            or any(type(i) is not int or not 0 <= i < len(v) for i in accessible)
            or baseline not in accessible or len(accessible) < DECISION_BUDGET):
        raise ValueError('invalid public catalogue or accessible organizations')
    # This rule depends only on catalogue indices and access, not on returns,
    # but it was chosen after the historical study and is exploratory.
    probes = sorted(accessible)[:DECISION_BUDGET]
    if baseline not in probes:
        raise ValueError('the fixed design must include the status quo')
    selected = support_only_selection(probes, v[probes], c, baseline, targets)
    # This post-selection check uses the privileged exhaustive reference only
    # to detect an already-visible support violation; it cannot establish that
    # the support holds for other scenes or physical executions.
    if np.any(v < SUPPORT[0]) or np.any(v > SUPPORT[1]):
        raise ValueError('archived exhaustive reference violates the assumed support')
    net = v - c
    oracle = float(np.max(net[targets]))
    method_regret = oracle-float(net[selected])
    comparisons = {}
    for method in COMPARATORS:
        rec = archived[method]
        q = rec['queries']
        chosen = rec['selected']
        if (type(chosen) is not int or chosen not in targets or not isinstance(q, list)
                or len(q) != DECISION_BUDGET):
            raise ValueError('comparator violates deployment targets or decision budget')
        for step, query in enumerate(q):
            i = query.get('index') if isinstance(query, dict) else None
            value = query.get('value') if isinstance(query, dict) else None
            if (type(i) is not int or i not in accessible or type(query.get('step')) is not int
                    or query.get('step') != step
                    or isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isclose(value, float(v[i]), rel_tol=0., abs_tol=1e-6)):
                raise ValueError('comparator query differs from accessible archived feedback')
        regret = oracle-float(net[chosen])
        if not math.isclose(regret, rec['regret'], abs_tol=1e-8, rel_tol=0.):
            raise ValueError('comparator regret differs from reference')
        comparisons[method] = {'selected': chosen, 'regret': regret,
                               'difference': method_regret-regret, 'queries': len(q)}
    return {'seed': seed, 'probes': probes, 'selected': selected, 'regret': method_regret,
            'comparators': comparisons}


def summarize(rows, *, seed):
    if len(rows) < 2 or len({r['seed'] for r in rows}) != len(rows):
        raise ValueError('distinct scenes are needed')
    comparisons = {}
    for j, method in enumerate(COMPARATORS):
        d = np.asarray([r['comparators'][method]['difference'] for r in rows])
        interval = paired_bootstrap(d, seed+j, repetitions=20_000, family_size=4)
        comparisons[method] = {
            'cora_minus_comparator_mean_regret': float(np.mean(d)),
            'approximate_adjusted_bootstrap_interval': interval['interval'],
            'bootstrap_status': interval['status'],
            'lower_tied_higher_at_1e-6': [int(np.sum(d < -1e-6)),
                                         int(np.sum(np.abs(d) <= 1e-6)),
                                         int(np.sum(d > 1e-6))],
        }
    return {'scenes': len(rows), 'support_only_mean_regret': float(np.mean([r['regret'] for r in rows])),
            'comparisons': comparisons, 'records': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    dest = args.output.resolve()
    if any(dest.is_relative_to(ROOT / p) for p in ('outputs', 'imports')):
        raise ValueError('historical outputs and imports are read-only')
    if dest.exists():
        raise FileExistsError(dest)
    prior, plans, units, external = load_inputs()
    source_paths = [Path(__file__), ROOT / 'scripts/replay_jaxnav_bandit_budgets.py',
                    ROOT / 'scripts/analyze_jaxnav_amortized_baseline.py']
    source_hashes = {str(p.relative_to(ROOT)): sha(p) for p in source_paths}
    external_analysis = ROOT / 'outputs/external-baseline-jaxnav-v2-20261205/external-analysis.json'
    external_digest = sha(external_analysis)
    scenarios = {}
    for context_index, context in enumerate(CONTEXTS):
        old = external[f'{context}/restricted_12']
        by_seed = {r['seed']: r for r in old}
        if len(by_seed) != 200 or set(by_seed) != set(units['external']):
            raise ValueError('incomplete or duplicated archived comparator cohort')
        rows = []
        for seed, folder in sorted(units['external'].items()):
            inputs = [folder / 'status.json', folder / 'manifest.json', folder / 'results.json',
                      folder / 'physical_probes.npz',
                      folder / f'jaxnav_raw/{context}_2/seed_{seed}.json']
            before = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
            view = _read_unit(folder, seed, plans, check_decisions=True)[context]
            row = evaluate_view(plans[context], view['values'], view['costs'],
                                by_seed[seed]['methods'], seed=seed)
            if {str(p.relative_to(ROOT)): sha(p) for p in inputs} != before:
                raise ValueError('archived scene changed during replay')
            rows.append({**row, 'input_sha256': before})
        scenarios[context] = summarize(rows, seed=202612130+2*context_index)
    if ({str(p.relative_to(ROOT)): sha(p) for p in source_paths} != source_hashes
            or sha(external_analysis) != external_digest):
        raise ValueError('analysis source or archived comparator results changed')
    report = {'format': 'cora-jaxnav-support-only-posthoc-v1',
              'status': 'complete', 'source_sha256': source_hashes,
              'prior_report_sha256': sha(ROOT / 'experiments/jaxnav_amortized_accessible_posthoc_v6/report.json'),
              'external_analysis_sha256': external_digest,
              'external_seal_sha256': prior['external_seal_sha256'],
              'scope': ('Post-hoc replay of historical deterministic simulations. The index-only design and '
                        'support were chosen after the data were available. Simulated decision queries and '
                        'bandit comparisons do not establish equal preparation, computation or total budgets.'),
              'support': list(SUPPORT), 'support_status': ('Assumed finite common support, not formally '
                    'established on the archived binaries. Every archived exhaustive reference is checked '
                    'after selection; this does not prove validity on other scenes. Existing native bound '
                    'is much smaller under its assumptions.'),
              'structural_radius': (SUPPORT[1]-SUPPORT[0])/2, 'calibration_data_used': 0,
              'cora_variant_scope': ('The support-only compatible-set rule equals the best tested organization; '
                    'it does not exploit predictions of untested targets and is not the historical CORA method.'),
              'query_rule': 'First 12 testable catalogue indices, including the status quo',
              'comparison': ('12 decision queries per method on the same scenes, costs and access. '
                    'Adapted bandits do not inherit published guarantees. Reference queries are outside budget.'),
              'bootstrap_scope': ('Approximate post-hoc 95% percentile bootstrap over 200 scenes per context, '
                    'Bonferroni for four comparisons, conditional on historical data and fixed design.'),
              'scenarios': scenarios}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps({context: {k: v for k, v in value.items() if k != 'records'}
                      for context, value in scenarios.items()}, indent=2))


if __name__ == '__main__':
    main()

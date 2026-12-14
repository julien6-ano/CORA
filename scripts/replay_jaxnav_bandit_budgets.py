"""Post-hoc JaxNav bandit replay; no new simulator episodes or certificate.

Run the archived 12-query verification first. Only if every archived decision
and query order matches may the exploratory 16/18/20-query analysis be run.
Reference returns simulate feedback under fixed-scene determinism; the full
catalogue is used only for evaluation. Costs and resource caveats are in the
companion documentation, not inferred from equal query counts.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
from collections import Counter
from pathlib import Path

import numpy as np
import scipy

try:
    from .analyze_jaxnav_amortized_baseline import _plans, _read_unit, _unit_map, read_json, sha
except ImportError:  # Running the file directly places scripts/ on sys.path.
    from analyze_jaxnav_amortized_baseline import _plans, _read_unit, _unit_map, read_json, sha
from cora.benchmarks.alieva import run_alieva
from cora.benchmarks.rage import run_rage
from cora.reconfiguration.external_jaxnav_comparison import RAGE_CONFIG, guarded_observer, public_problem


ROOT = Path(__file__).resolve().parents[1]
DEEP = ROOT / 'outputs/jaxnav-deep-frozen-root-20261205'
EXTERNAL = ROOT / 'outputs/external-baseline-jaxnav-v2-20261205'
EXT_SEAL = ROOT / 'configs/external_baseline_jaxnav_v2_seal.json'
PREVIOUS = ROOT / 'experiments/jaxnav_amortized_accessible_posthoc_v6/report.json'
PREVIOUS_SHA = '7debaa626544a64af1c11185f648f2a6fd0d56adbf25bce063ba2214483ac939'
CONTEXTS = ('isolated', 'shared')
METHODS = ('capped_rage', 'alieva_single_phase')
BUDGETS = (16, 18, 20)
SOURCES = ('scripts/replay_jaxnav_bandit_budgets.py', 'scripts/analyze_jaxnav_amortized_baseline.py',
           'src/cora/reconfiguration/external_jaxnav_comparison.py', 'src/cora/benchmarks/rage.py',
           'src/cora/benchmarks/alieva.py', 'src/cora/benchmarks/problems.py',
           'src/cora/benchmarks/methods.py', 'src/cora/vendor/rage_upstream.py')


def fingerprints():
    return {p: sha(ROOT / p) for p in SOURCES}


def runtime_environment():
    """Require and record the single-threaded BLAS environment used in replay."""
    try:
        import threadpoolctl
    except ImportError as error:
        raise RuntimeError('Install the optional audit dependency threadpoolctl==3.8.0 in .venv') from error
    variables = {name: os.environ.get(name) for name in
                 ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                  'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')}
    if variables['OPENBLAS_NUM_THREADS'] != '1' or variables['OMP_NUM_THREADS'] != '1':
        raise ValueError('Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 before Python starts')
    if threadpoolctl.__version__ != '3.8.0':
        raise ValueError('The audit requires threadpoolctl==3.8.0')
    libraries = threadpoolctl.threadpool_info()
    if not any(lib.get('user_api') == 'blas' for lib in libraries):
        raise ValueError('No BLAS thread pool was detected after imports')
    if any(lib.get('num_threads') != 1 for lib in libraries):
        raise ValueError('Every detected BLAS/OpenMP thread pool must use one thread')
    pools = []
    for lib in libraries:
        path = Path(lib['filepath']).resolve()
        if not path.is_file():
            raise ValueError('A detected numerical library could not be hashed')
        pools.append({'user_api': lib.get('user_api'), 'internal_api': lib.get('internal_api'),
                      'prefix': lib.get('prefix'), 'threads': lib.get('num_threads'),
                      'version': lib.get('version'), 'threading_layer': lib.get('threading_layer'),
                      'architecture': lib.get('architecture'), 'filepath': str(path), 'sha256': sha(path)})
    return {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
            'threadpoolctl': threadpoolctl.__version__, 'thread_variables': variables,
            'threadpools': sorted(pools, key=lambda lib: (str(lib['prefix']), lib['filepath']))}


def candidate(plan, values, costs, budget, method):
    """Simulate one rule using only guarded feedback from permitted states."""
    if type(budget) is not int or budget < 1 or method not in METHODS:
        raise ValueError('invalid budget or method')
    values, costs = np.asarray(values, float), np.asarray(costs, float)
    if values.ndim != 1 or costs.shape != values.shape or not np.isfinite(values).all():
        raise ValueError('invalid archived catalogue')
    public_plan = dict(plan, costs=costs.tolist())
    public = public_problem(public_plan)
    query, log = guarded_observer(lambda index, _: values[index], plan['accessible'], budget=budget)
    if method == 'capped_rage':
        decisions, _ = run_rage(public, query, [budget], 0, dict(RAGE_CONFIG))
    else:
        decisions, _ = run_alieva(public, query, [budget], 0, {'alieva_mode': 'single_phase_transductive'})
    decision = decisions[0]
    selected = decision['selected_index']
    if (type(selected) is not int or selected not in plan['targets'] or len(log) > budget
            or any(q['index'] not in plan['accessible'] for q in log)
            or decision['certified'] is not False):
        raise ValueError('baseline violated access, budget, or diagnostic scope')
    return {'selected': selected, 'queries': log, 'phase_rank': decision['phases'][0]['phase_rank'],
            'truncated': decision.get('truncated'), 'certified': False}


def load_inputs():
    """Link the existing audited report to archived units and exact query metadata."""
    if sha(PREVIOUS) != PREVIOUS_SHA:
        raise ValueError('prior paired report changed')
    report = read_json(PREVIOUS)
    helper = ROOT / 'scripts/analyze_jaxnav_amortized_baseline.py'
    if report['analysis_sha256'] != sha(helper):
        raise ValueError('prior report analysis source changed')
    final = read_json(DEEP / 'configs/jaxnav_deep_final_seal.json')
    calibration = read_json(DEEP / 'configs/jaxnav_deep_calibration_seal.json')
    external = read_json(EXT_SEAL)
    if (sha(DEEP / 'configs/jaxnav_deep_final_seal.json') != report['final_seal_sha256']
            or sha(DEEP / 'configs/jaxnav_deep_calibration_seal.json') != report['calibration_seal_sha256']
            or sha(EXT_SEAL) != report['external_seal_sha256']):
        raise ValueError('archived seals differ from the audited report')
    protocol = DEEP / final['protocol']
    if sha(protocol) != final['protocol_sha256'] or external['protocol_sha256'] != final['protocol_sha256']:
        raise ValueError('archived protocols differ')
    plans = _plans(read_json(protocol))
    deep, ext, cal = final['assessment_seeds'], external['assessment_seeds'], calibration['assessment_seeds']
    if (len(deep) != 200 or len(ext) != 200 or len(cal) != 80
            or len(set(deep)) != 200 or len(set(ext)) != 200 or len(set(cal)) != 80
            or set(deep) & set(ext) or set(deep) & set(cal) or set(ext) & set(cal)):
        raise ValueError('cohort identities overlap or are incomplete')
    ext_analysis = EXTERNAL / 'external-analysis.json'
    audit = read_json(EXTERNAL / 'external-analysis-audit.json')
    if audit.get('status') != 'passed' or audit.get('analysis_sha256') != sha(ext_analysis):
        raise ValueError('external analysis does not match its audit')
    external_records = read_json(ext_analysis)['records']
    units = {
        'deep': _unit_map(DEEP / 'outputs/jaxnav-deep-final-20261205/retrieved', deep,
                          report['final_seal_sha256'], final['protocol_sha256']),
        'external': _unit_map(EXTERNAL / 'retrieved', ext,
                              report['external_seal_sha256'], external['protocol_sha256']),
    }
    return report, plans, units, external_records


def verify_12(plans, units, external_records):
    """Require exact query order and proposal replay on every archived view."""
    counts = Counter()
    records = {c: {r['seed']: r for r in external_records[f'{c}/restricted_12']} for c in CONTEXTS}
    if any(len(records[c]) != len(units['external']) or set(records[c]) != set(units['external']) for c in CONTEXTS):
        raise ValueError('external baseline views do not cover the sealed scene list')
    for seed, folder in sorted(units['external'].items()):
        views = _read_unit(folder, seed, plans, check_decisions=True)
        for context in CONTEXTS:
            for method in METHODS:
                result = candidate(plans[context], views[context]['values'], views[context]['costs'], 12, method)
                archived = records[context][seed]['methods'][method]
                if (result['selected'] != archived['selected']
                        or [q['index'] for q in result['queries']] != [q['index'] for q in archived['queries']]
                        or len(result['queries']) != 12
                        or any(not math.isclose(q['value'], a['value'], rel_tol=0., abs_tol=1e-6)
                               for q, a in zip(result['queries'], archived['queries']))):
                    raise ValueError(f'12-query replay mismatch: {context}, {seed}, {method}')
                counts[f'{context}/{method}'] += 1
    return dict(counts)


def paired_bootstrap(differences, seed, *, repetitions=20_000, family_size=24):
    """Approximate post-hoc interval; a constant sample yields no interval."""
    d = np.asarray(differences, dtype=float)
    if (d.ndim != 1 or len(d) < 2 or not np.isfinite(d).all()
            or type(seed) is not int or seed < 0 or type(repetitions) is not int or repetitions < 1
            or type(family_size) is not int or family_size < 1):
        raise ValueError('invalid bootstrap inputs')
    if np.all(d == d[0]):
        return {'interval': None, 'status': 'constant_no_interval'}
    rng = np.random.default_rng(seed)
    draws = d[rng.integers(0, len(d), (repetitions, len(d)))].mean(axis=1)
    lower, upper = np.quantile(draws, [.05 / (2 * family_size), 1 - .05 / (2 * family_size)])
    return {'interval': [float(lower), float(upper)], 'status': 'approximate_posthoc'}


def explore(plans, units, report):
    """Perform every predefined scenario; never hide a failed or missing unit."""
    rows = {}
    lookup = {cohort: {ctx: {r['seed']: r for r in report['cohorts'][cohort][ctx]['records']}
                       for ctx in CONTEXTS} for cohort in units}
    for cohort, by_seed in units.items():
        for seed, folder in sorted(by_seed.items()):
            views = _read_unit(folder, seed, plans, check_decisions=True)
            for context in CONTEXTS:
                view = views[context]
                old = lookup[cohort][context][seed]
                if view['cora_index'] != old['cora_index']:
                    raise ValueError('archived CORA proposal changed')
                net = view['values'] - view['costs']
                oracle = float(np.max(net))
                cora_regret = oracle - float(net[view['cora_index']])
                if not math.isclose(cora_regret, old['cora_regret'], abs_tol=1e-8, rel_tol=0.):
                    raise ValueError('archived CORA regret changed')
                for budget in BUDGETS:
                    for method in METHODS:
                        decision = candidate(plans[context], view['values'], view['costs'], budget, method)
                        delta = cora_regret - (oracle - float(net[decision['selected']]))
                        key = (cohort, context, budget, method)
                        rows.setdefault(key, []).append({'seed': seed, 'difference': delta,
                            'cora_selected': view['cora_index'], 'baseline_selected': decision['selected'],
                            'queries': decision['queries'], 'phase_rank': decision['phase_rank'],
                            'truncated': decision['truncated']})
    if len(rows) != 24 or any(len(group) != 200 for group in rows.values()):
        raise ValueError('incomplete post-hoc comparison family')
    summaries = {}
    for group_index, (key, records) in enumerate(sorted(rows.items())):
        d = np.asarray([r['difference'] for r in records])
        counts = Counter('lower' if x < -1e-6 else 'higher' if x > 1e-6 else 'tied' for x in d)
        # 24 predefined comparisons, 20 000 scene-bootstrap resamples; the
        # interval is an approximate, post-hoc descriptive diagnostic only.
        bootstrap = paired_bootstrap(d, 202612120 + group_index)
        summaries['/'.join(map(str, key))] = {'mean_difference': float(d.mean()),
            'bootstrap_interval_approximate': bootstrap['interval'], 'bootstrap_status': bootstrap['status'],
            'counts_1e-6': dict(counts),
            'phase_rank': dict(Counter(r['phase_rank'] for r in records)), 'records': records}
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('verify12', 'explore'), required=True)
    parser.add_argument('--verification', help='completed verify12 report, required for exploration')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    out = Path(args.output).resolve()
    if any(out.is_relative_to(path.resolve()) for path in (DEEP, EXTERNAL, ROOT / 'outputs', ROOT / 'imports')):
        raise ValueError('outputs and historical archives are read-only')
    if out.exists():
        raise FileExistsError('refusing to overwrite an existing report')
    environment = runtime_environment()
    sources = fingerprints()
    report, plans, units, external = load_inputs()
    if args.stage == 'verify12':
        result = {'status': 'verified', 'verified_views': verify_12(plans, units, external)}
    else:
        if not args.verification:
            raise ValueError('the completed 12-query verification is required first')
        verification = read_json(args.verification)
        if (verification.get('status') != 'verified' or verification.get('sources') != sources
                or verification.get('prior_report_sha256') != PREVIOUS_SHA
                or verification.get('environment') != environment
                or verification.get('verified_views') != {f'{c}/{m}': 200 for c in CONTEXTS for m in METHODS}):
            raise ValueError('12-query verification is incomplete or from different sources')
        result = {'status': 'complete', 'scenarios': explore(plans, units, report)}
    if fingerprints() != sources or runtime_environment() != environment:
        raise ValueError('sources or numerical environment changed during replay')
    result.update(format='cora-jaxnav-posthoc-budgeted-bandits-v1', stage=args.stage,
                  prior_report_sha256=PREVIOUS_SHA, sources=sources,
                  environment=environment,
                  scope=('Post-hoc replay of deterministic reference returns, not new independent observations. '
                         'CORA calibration costs are at least 1600 returns/context, shared under declared scenarios; '
                         'complete preparation, compute, and deployed path costs are unknown. Adaptations are not '
                         'the published bandit algorithms and inherit no published guarantee.'))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'scenarios'}, indent=2))


if __name__ == '__main__':
    main()

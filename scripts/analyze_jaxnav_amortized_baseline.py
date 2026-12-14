"""Post-hoc JaxNav comparison with an exhaustive accessible-set baseline.

Historical full-reference returns simulate the baseline's 18 distinct tests;
they are never supplied to CORA. The 80-catalogue H3 calibration cost is
amortized over the 200 historical decisions as a *partial data budget* only.
This analysis is exploratory and cannot establish equal end-to-end budgets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import tarfile
from collections import Counter, deque
from fractions import Fraction
from itertools import permutations
from pathlib import Path

import numpy as np


CONTEXTS = ('isolated', 'shared')
TOLERANCE = 1e-6  # historical probe/reference reproducibility tolerance
BOOTSTRAP_REPETITIONS = 10_000
BOOTSTRAP_SEEDS = {'deep/isolated': 202612120, 'deep/shared': 202612121,
                   'external/isolated': 202612122, 'external/shared': 202612123}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def _checked_file(folder, manifest, relative):
    path = (folder / relative).resolve()
    if not path.is_relative_to(folder.resolve()) or not path.is_file():
        raise ValueError(f'missing or unsafe artifact: {relative}')
    if manifest.get('files', {}).get(relative) != sha(path):
        raise ValueError(f'artifact hash mismatch: {relative}')
    return path


def _unit_map(folder, expected_seeds, seal_sha, protocol_sha):
    found = {}
    for path in sorted(folder.glob('*/units/jaxnav-*/status.json')):
        status = read_json(path)
        seed = status.get('seed')
        if (type(seed) is not int or seed not in expected_seeds or seed in found
                or status.get('domain') != 'jaxnav' or status.get('status') != 'complete'
                or status.get('source_integrity_after_execution') != 'verified'
                or status.get('seal_sha256') != seal_sha
                or status.get('protocol_sha256') != protocol_sha):
            raise ValueError('invalid, unexpected or duplicate archived unit')
        found[seed] = path.parent
    if set(found) != set(expected_seeds):
        raise ValueError('archived units do not match the complete seed list')
    return found


def _plans(protocol):
    if protocol.get('horizon') != 120 or protocol.get('jaxnav_gamma') != .99:
        raise ValueError('unsupported simulator horizon or discount')
    plans = {}
    for context in CONTEXTS:
        plan = protocol['plans'][f'jaxnav/{context}/restricted']
        states, accessible = plan['states'], plan['accessible']
        targets, baseline = plan['targets'], plan['baseline']
        if len(states) != 20 or len(accessible) != 18 or len(set(accessible)) != 18:
            raise ValueError('unexpected catalogue or access cardinality')
        actual = {i for i, state in enumerate(states)
                  if tuple(state) not in {(0, 1), (1, 0)} and i in targets}
        if (set(accessible) != actual or set(targets) != set(range(20))
                or baseline not in accessible):
            raise ValueError('test access or reference candidates do not match the historical plan')
        counts = plan['plan']['decision']
        if len(counts) != 20 or any(type(c) is not int or c not in (0, 1) for c in counts):
            raise ValueError('decision plan must contain only single tests')
        if sum(counts) != 12 or not {i for i, c in enumerate(counts) if c}.issubset(actual):
            raise ValueError('decision tests do not satisfy the restricted budget')
        plans[context] = plan
    return plans


def costs_from_states(states, baseline):
    """Independent BFS for the historical nominal 0.01 per transposition."""
    local = list(permutations(range(3)))
    if (len({tuple(s) for s in states}) != len(states)
            or any(len(s) != 2 or any(type(x) is not int or not 0 <= x < 6 for x in s)
                   for s in states) or not 0 <= baseline < len(states)):
        raise ValueError('invalid two-group catalogue')
    adjacency = [[] for _ in states]
    for i, first in enumerate(states):
        for j, second in enumerate(states):
            changed = [b for b in (0, 1) if first[b] != second[b]]
            if len(changed) == 1:
                b = changed[0]
                if sum(a != c for a, c in zip(local[first[b]], local[second[b]])) == 2:
                    adjacency[i].append(j)
    distances = [None] * len(states)
    distances[baseline] = 0
    queue = deque([baseline])
    while queue:
        u = queue.popleft()
        for v in adjacency[u]:
            if distances[v] is None:
                distances[v] = distances[u] + 1
                queue.append(v)
    if any(d is None for d in distances):
        raise ValueError('historical target catalogue is not reachable')
    return np.asarray([.01 * d for d in distances])


def _read_unit(folder, seed, plans, *, check_decisions):
    manifest = read_json(folder / 'manifest.json')
    data = read_json(_checked_file(folder, manifest, 'results.json'))
    result = {}
    probe_file = _checked_file(folder, manifest, 'physical_probes.npz') if check_decisions else None
    probes = np.load(probe_file, allow_pickle=False) if probe_file else None
    try:
        for context in CONTEXTS:
            raw_path = f'jaxnav_raw/{context}_2/seed_{seed}.json'
            raw = read_json(_checked_file(folder, manifest, raw_path))
            plan = plans[context]
            values = np.asarray(raw['values'], dtype=float)
            costs = np.asarray(raw['costs'], dtype=float)
            reference = np.asarray(data[context]['reference'], dtype=float)
            if (raw.get('format') != 'cora-conditioned-native-v1' or raw.get('scene') != context
                    or raw.get('seed') != seed or raw.get('blocks') != 2 or raw['states'] != plan['states']
                    or values.shape != (20,) or costs.shape != (20,) or not np.isfinite(values).all()
                    or not np.isfinite(costs).all() or np.any(costs < 0)
                    or costs[plan['baseline']] != 0 or not np.array_equal(values, reference)
                    or not np.allclose(costs, costs_from_states(raw['states'], plan['baseline']), rtol=0., atol=1e-12)
                    or data[context].get('physical_reference_rollouts') != 20):
                raise ValueError('reference scene, values or costs disagree with the protocol')
            record = {'seed': seed, 'values': values, 'costs': costs}
            if check_decisions:
                view = data[context]['views']['restricted']['decision']
                counts = plan['plan']['decision']
                expected_indices = np.flatnonzero(counts)
                prefix = f'{context}__restricted__decision'
                indices = np.asarray(probes[prefix + '__indices'])
                observed = np.asarray(probes[prefix + '__returns'], dtype=float)
                selection = view['selection']['conditioned']
                if (view['counts'] != counts or view['budget'] != 12
                        or view['experiments'] != expected_indices.tolist()
                        or not np.array_equal(indices, expected_indices)
                        or observed.shape != (12,) or not np.isfinite(observed).all()
                        or not np.allclose(observed, values[indices], atol=TOLERANCE, rtol=0.)
                        or not np.array_equal(observed, np.asarray(view['means'], dtype=float))
                        or type(selection) is not int or selection not in plan['targets']
                        or view['selection']['affine'] != selection
                        or view['scores']['conditioned']['selected'] != selection):
                    raise ValueError('physical probes or affine/conditioned proposals disagree with the archived view')
                record['cora_index'] = selection
                record['historical_regret'] = view['scores']['conditioned']['regret_reference_point']
                record['max_probe_reference_error'] = float(np.max(np.abs(observed - values[indices])))
            result[context] = record
    finally:
        if probes is not None:
            probes.close()
    return result


def summarize_rows(rows, accessible, baseline, *, context, cohort, calibration_scenes, tests_per_scene=12):
    """Return paired descriptive effects; each row is one independent scene unit."""
    bootstrap_key = f'{cohort}/{context}'
    if bootstrap_key not in BOOTSTRAP_SEEDS or not rows or len(set(accessible)) != len(accessible):
        raise ValueError('invalid context, access or empty scene set')
    if type(calibration_scenes) is not int or calibration_scenes < 1:
        raise ValueError('the H3 calibration count must be declared')
    identity = [r['seed'] for r in rows]
    if len(set(identity)) != len(identity):
        raise ValueError('duplicate scene seed')
    differences, cora_regrets, baseline_regrets, records = [], [], [], []
    comparison = Counter()
    max_error = 0.
    for row in rows:
        values, costs = np.asarray(row['values'], float), np.asarray(row['costs'], float)
        if (values.ndim != 1 or costs.shape != values.shape or not np.isfinite(values).all()
                or not np.isfinite(costs).all() or np.any(costs < 0) or costs[baseline] != 0
                or any(type(i) is not int or i < 0 or i >= len(values) for i in accessible)
                or baseline not in accessible or type(row['cora_index']) is not int
                or not 0 <= row['cora_index'] < len(values)):
            raise ValueError('invalid values, indices, reachability or costs')
        net = values - costs
        # Access list is fixed independently of returns; stable index breaks ties.
        best_accessible = min(accessible, key=lambda i: (-net[i], i))
        oracle = float(np.max(net))
        cora_regret = oracle - float(net[row['cora_index']])
        baseline_regret = oracle - float(net[best_accessible])
        if not math.isclose(cora_regret, float(row['historical_regret']), rel_tol=0., abs_tol=1e-8):
            raise ValueError('archived CORA regret disagrees with common costs and reference')
        diff = cora_regret - baseline_regret
        comparison['cora_lower_regret' if diff < -TOLERANCE else
                   'cora_higher_regret' if diff > TOLERANCE else 'tie_within_tolerance'] += 1
        differences.append(diff)
        cora_regrets.append(cora_regret)
        baseline_regrets.append(baseline_regret)
        max_error = max(max_error, row['max_probe_reference_error'])
        records.append({'seed': row['seed'], 'cora_index': row['cora_index'],
                        'best_accessible_index': best_accessible, 'cora_regret': cora_regret,
                        'best_accessible_regret': baseline_regret, 'difference': diff})
    differences = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEEDS[bootstrap_key])
    boot = differences[rng.integers(0, len(rows), (BOOTSTRAP_REPETITIONS, len(rows)))].mean(axis=1)
    calibration_returns = calibration_scenes * len(rows[0]['values'])
    amortized = Fraction(calibration_returns, len(rows))
    minimal_cora = tests_per_scene + amortized
    return {'scenes': len(rows), 'tested_accessible_organizations': len(accessible),
            'cora_tests_per_scene': tests_per_scene, 'h3_calibration_catalogs': calibration_scenes,
            'h3_calibration_return_count_per_context': calibration_returns,
            'cora_h3_returns_amortized_per_scene': str(amortized),
            'cora_known_data_per_scene_lower_bound': str(minimal_cora),
            'baseline_distinct_tests_per_scene': len(accessible),
            'baseline_extra_repeats_to_match_data_lower_bound': str(max(Fraction(0), minimal_cora-len(accessible))),
            'oracle_reference_episodes_per_scene_outside_budget': len(rows[0]['values']),
            'cora_mean_regret': float(np.mean(cora_regrets)),
            'best_accessible_mean_regret': float(np.mean(baseline_regrets)),
            'cora_minus_best_accessible_mean_regret': float(differences.mean()),
            'exploratory_bonferroni_95_percentile_ci': np.quantile(boot, [.00625, .99375]).tolist(),
            'bootstrap_repetitions': BOOTSTRAP_REPETITIONS,
            'bootstrap_seed': BOOTSTRAP_SEEDS[bootstrap_key],
            'family_size_for_two_cohorts_and_two_contexts': 4,
            'comparison_counts_at_1e-6_tolerance': dict(comparison),
            'max_physical_probe_reference_abs_error': max_error, 'records': records}


def _verify_tar_sources(snapshot, expected):
    """Hash regular source members without extracting the archive."""
    with tarfile.open(snapshot, 'r:gz') as archive:
        members = {}
        for item in archive:
            if item.name in members:
                raise ValueError('duplicate archived source path')
            members[item.name] = item
        for name, digest in expected.items():
            member = members.get(name)
            if member is None or not member.isfile() or name.startswith('/') or '..' in Path(name).parts:
                raise ValueError(f'missing or unsafe snapshot source: {name}')
            stream = archive.extractfile(member)
            if stream is None or hashlib.sha256(stream.read()).hexdigest() != digest:
                raise ValueError(f'snapshot source hash mismatch: {name}')


def analyze_archive(root, external_root, external_seal_path):
    """Verify two disjoint archived cohorts and the new post-hoc baseline."""
    root = Path(root).resolve()
    external_root = Path(external_root).resolve()
    external_seal_path = Path(external_seal_path).resolve()
    final_seal_path = root / 'configs/jaxnav_deep_final_seal.json'
    calibration_seal_path = root / 'configs/jaxnav_deep_calibration_seal.json'
    final_seal, calibration_seal, external_seal = (read_json(final_seal_path),
                                                  read_json(calibration_seal_path),
                                                  read_json(external_seal_path))
    final_sha, calibration_sha = sha(final_seal_path), sha(calibration_seal_path)
    external_sha = sha(external_seal_path)
    if final_seal['calibration_seal_sha256'] != calibration_sha:
        raise ValueError('final seal does not reference the archived calibration')
    protocol_path = (root / final_seal['protocol']).resolve()
    if not protocol_path.is_relative_to(root) or sha(protocol_path) != final_seal['protocol_sha256']:
        raise ValueError('frozen protocol hash mismatch')
    protocol = read_json(protocol_path)
    plans = _plans(protocol)
    for context in CONTEXTS:
        if final_seal['calibration_bounds'][context]['threshold'] != plans[context]['eta']:
            raise ValueError('historical H3 threshold differs from the frozen calibration')
    for rel, expected in final_seal['source_hashes'].items():
        path = (root / rel).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha(path) != expected:
            raise ValueError(f'archived source mismatch: {rel}')
    assessment = final_seal['assessment_seeds']
    calibration = calibration_seal['assessment_seeds']
    external = external_seal['assessment_seeds']
    if (len(assessment) != 200 or len(set(assessment)) != 200
            or len(calibration) != 80 or len(set(calibration)) != 80
            or len(external) != 200 or len(set(external)) != 200
            or set(assessment) & set(calibration) or set(external) & set(calibration)
            or set(assessment) & set(external)):
        raise ValueError('expected 80 calibration and two disjoint sets of 200 scene identities')
    if (external_seal['protocol_sha256'] != final_seal['protocol_sha256']
            or external_seal.get('previous_final_seal_sha256') != final_sha):
        raise ValueError('external cohort does not reference the same fixed protocol and calibration')
    _verify_tar_sources(external_root / 'snapshot.tar.gz', external_seal['source_hashes'])
    for phase, count, digest in [('calibration', 80, calibration_sha), ('final', 200, final_sha)]:
        audit = read_json(root / f'outputs/jaxnav-deep-{phase}-20261205/audit.json')
        if audit.get('status') != 'passed' or audit.get('unit_count') != count or audit.get('seal_sha256') != digest:
            raise ValueError('archived phase audit incomplete or inconsistent')
    calibration_units = _unit_map(root / 'outputs/jaxnav-deep-calibration-20261205/retrieved', calibration,
                                  calibration_sha, calibration_seal['protocol_sha256'])
    final_units = _unit_map(root / 'outputs/jaxnav-deep-final-20261205/retrieved', assessment,
                            final_sha, final_seal['protocol_sha256'])
    external_audit = read_json(external_root / 'audit.json')
    if (external_audit.get('status') != 'passed' or external_audit.get('unit_count') != 200
            or external_audit.get('seal_sha256') != external_sha):
        raise ValueError('external cohort audit incomplete or inconsistent')
    external_analysis_path = external_root / 'external-analysis.json'
    external_analysis_audit = read_json(external_root / 'external-analysis-audit.json')
    if (external_analysis_audit.get('status') != 'passed'
            or external_analysis_audit.get('scene_count') != 200
            or external_analysis_audit.get('seal_sha256') != external_sha
            or external_analysis_audit.get('analysis_sha256') != sha(external_analysis_path)):
        raise ValueError('external comparison audit incomplete or inconsistent')
    external_analysis = read_json(external_analysis_path)
    if external_analysis.get('seal_sha256') != external_sha or external_analysis.get('failures') != []:
        raise ValueError('external comparison archive has failures or mismatched seal')
    external_units = _unit_map(external_root / 'retrieved', external,
                               external_sha, external_seal['protocol_sha256'])
    for seed in calibration:
        _read_unit(calibration_units[seed], seed, plans, check_decisions=False)
    records = {cohort: {context: [] for context in CONTEXTS} for cohort in ('deep', 'external')}
    external_by_context = {}
    for context in CONTEXTS:
        rows = external_analysis['records'][f'{context}/restricted_12']
        mapping = {row['seed']: row for row in rows}
        if len(rows) != len(mapping) or set(mapping) != set(external):
            raise ValueError('external comparison records differ from the frozen cohort')
        external_by_context[context] = mapping
    for cohort, seeds, units_by_seed in [('deep', assessment, final_units), ('external', external, external_units)]:
        for seed in seeds:
            units = _read_unit(units_by_seed[seed], seed, plans, check_decisions=True)
            for context in CONTEXTS:
                row = units[context]
                if cohort == 'external':
                    archived = external_by_context[context][seed]['methods']['cora']
                    if (archived['selected'] != row['cora_index']
                            or not math.isclose(archived['regret'], row['historical_regret'], abs_tol=1e-8, rel_tol=0.)):
                        raise ValueError('external CORA selection disagrees with archived comparison')
                records[cohort][context].append(row)
    output = {cohort: {context: summarize_rows(records[cohort][context], plans[context]['accessible'],
                                               plans[context]['baseline'], context=context, cohort=cohort,
                                               calibration_scenes=len(calibration)) for context in CONTEXTS}
              for cohort in ('deep', 'external')}
    return {'format': 'cora-jaxnav-amortized-accessible-baseline-posthoc-v1',
            'scope': ('Exploratory post-hoc analysis of previously assessed deterministic JaxNav scenes; '
                      'bootstrap intervals condition on the fixed calibration and are not confirmatory.'),
            'budget_scope': ('CORA counts decision tests plus one shared full-catalog H3 calibration, '
                             'amortized over either cohort of 200 scenes, charged separately in each scenario. '
                             'Preparation, compute, deployment '
                             'and baseline tuning costs are not fully established. This is not a full-budget comparison.'),
            'baseline_scope': ('Each accessible organization is hypothetically measured once using archived '
                               'reference returns. Two unused calls could be repeats under deterministic rollout. '
                               'The exhaustive deployment oracle is separate and unavailable to selectors.'),
            'limitations': ['baseline and comparisons specified after outcomes were available',
                            'matching 18 simulated measurements depends on fixed-scene deterministic rollouts',
                            'historical nominal costs and atomically installed final organizations',
                            'affine and compatible-set selections coincide on these archives only; no general equivalence is established',
                            'formal arithmetic, per-scene H3 and independent provenance are not established',
                            'marginal H3 calibration for a future scene does not give simultaneous coverage over 200 or 400 decisions',
                            'under exact deterministic observations and correct costs the best-tested baseline is also non-degrading relative to the tested status quo',
                            'bootstrap assumes independent scene units and does not propagate calibration uncertainty',
                            'additional costs or equal end-to-end time, memory and data are unknown'],
            'final_seal_sha256': final_sha, 'calibration_seal_sha256': calibration_sha,
            'external_seal_sha256': external_sha, 'analysis_sha256': sha(__file__),
            'source_differences': {'only_in_external': sorted(set(external_seal['source_hashes']) - set(final_seal['source_hashes'])),
                                   'only_in_deep': sorted(set(final_seal['source_hashes']) - set(external_seal['source_hashes'])),
                                   'different_hashes': sorted(k for k in set(final_seal['source_hashes']) & set(external_seal['source_hashes'])
                                                              if final_seal['source_hashes'][k] != external_seal['source_hashes'][k])},
            'shared_calibration_across_both_cohorts': {'calibration_catalog_returns': len(calibration) * 20,
                'decisions_per_context': len(assessment) + len(external),
                'cora_known_data_per_decision_lower_bound': str(12 + Fraction(len(calibration)*20, len(assessment)+len(external))),
                'baseline_distinct_tests_per_decision': 18,
                'scope': ('One shared calibration charged once. The 16-return CORA amount is only a partial '
                          'lower bound; unknown additional costs prevent ranking its full data cost against 18.')},
            'cohorts': output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--external-root', required=True)
    parser.add_argument('--external-seal', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root, external_root, output = Path(args.root).resolve(), Path(args.external_root).resolve(), Path(args.output).resolve()
    repository = Path(__file__).resolve().parents[1]
    if any(output.is_relative_to(p) for p in (root, external_root, repository / 'outputs', repository / 'imports')):
        raise ValueError('output must be outside archived input directories')
    result = analyze_archive(root, external_root, args.external_seal)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({cohort: {context: {k: v for k, v in data.items() if k != 'records'}
                                for context, data in groups.items()}
                      for cohort, groups in result['cohorts'].items()}, indent=2))


if __name__ == '__main__':
    main()

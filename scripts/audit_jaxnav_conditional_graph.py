"""Recheck archived JaxNav intervals using exact bipartite shortest paths.

No simulator is run and no full-reference value enters interval construction.
Exactness applies only to the decimal inputs in the archive, not to the
physical assumptions, their provenance, or floating-point simulations.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from fractions import Fraction
import hashlib
from itertools import permutations
import json
import math
from pathlib import Path

try:
    from .replay_jaxnav_bandit_budgets import CONTEXTS, ROOT, load_inputs
except ImportError:
    from replay_jaxnav_bandit_budgets import CONTEXTS, ROOT, load_inputs


PRIOR = ROOT / 'experiments/jaxnav_conditional_certificates_20261212_v1/report.json'
PRIOR_SHA = 'b20f5a7d55fa9b614e24585bf0216e9f8599dc3970f1b61c651f547398a4a5ac'
TOL = 1e-8


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fraction(value):
    if isinstance(value, bool):
        raise ValueError('boolean is not a return or cost')
    try:
        return Fraction(str(value))
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError('finite rational input required') from error


def exact_intervals(states, features, experiments, means, eta, baseline, targets, costs):
    """Project exact observed returns through a two-block additive model.

    For a probe (i,j), the two directed edges encode
    ``mean-eta <= p_i-q_j <= mean+eta``. Shortest paths give the
    exact lower and upper values of an untested target, whose own residual
    ranges independently over [-eta,eta]. A tested status quo and exact
    probe means are required. No reference vector is accepted here.
    """
    states = [tuple(s) for s in states]
    if (not states or len(set(states)) != len(states)
            or any(len(s) != 2 or any(type(z) is not int or not 0 <= z < 6 for z in s) for s in states)):
        raise ValueError('unique two-block states in {0,...,5} required')
    expected = [[1] + [int(s[0] == j) for j in range(1, 6)]
                + [int(s[1] == j) for j in range(1, 6)] for s in states]
    if features != expected:
        raise ValueError('features must be the exact two-block reference coding')
    e, t = list(experiments), list(targets)
    if (not e or not t or len(e) != len(set(e)) or len(t) != len(set(t))
            or any(type(i) is not int or not 0 <= i < len(states) for i in e+t)
            or type(baseline) is not int or baseline not in e or baseline not in t
            or len(e) != len(means) or len(costs) != len(states)):
        raise ValueError('invalid probes, targets or baseline')
    y = [_fraction(v) for v in means]
    c, h = [_fraction(v) for v in costs], _fraction(eta)
    if h < 0 or any(v < 0 for v in c) or c[baseline] != 0:
        raise ValueError('nonnegative model bound and costs with zero baseline cost required')
    distance = [[None] * 12 for _ in range(12)]
    for i in range(12):
        distance[i][i] = Fraction(0)

    def edge(u, v, weight):
        old = distance[u][v]
        if old is None or weight < old:
            distance[u][v] = weight

    for index, value in zip(e, y):
        a, b = states[index]
        edge(6+b, a, value+h)
        edge(a, 6+b, -value+h)
    for k in range(12):
        for i in range(12):
            if distance[i][k] is None:
                continue
            for j in range(12):
                if distance[k][j] is not None:
                    edge(i, j, distance[i][k] + distance[k][j])
    if any(distance[i][i] < 0 for i in range(12)):
        raise ValueError('observations are incompatible with the model bound')
    observed = dict(zip(e, y))
    origin = observed[baseline]
    intervals = {}
    for target in t:
        if target in observed:
            low = high = observed[target] - origin - c[target]
        else:
            a, b = states[target]
            if distance[a][6+b] is None or distance[6+b][a] is None:
                raise ValueError('target has an unbounded interval')
            low = -distance[a][6+b] - h - origin - c[target]
            high = distance[6+b][a] + h - origin - c[target]
        intervals[target] = (low, high)
    return intervals


def nominal_costs(states, baseline):
    """Independently recompute the declared 0.01 transposition costs."""
    local = list(permutations(range(3)))
    adjacency = [[] for _ in states]
    for i, first in enumerate(states):
        for j, second in enumerate(states):
            changed = [b for b in (0, 1) if first[b] != second[b]]
            if len(changed) == 1:
                b = changed[0]
                if sum(a != c for a, c in zip(local[first[b]], local[second[b]])) == 2:
                    adjacency[i].append(j)
    distance = [None] * len(states)
    distance[baseline] = 0
    queue = deque([baseline])
    while queue:
        i = queue.popleft()
        for j in adjacency[i]:
            if distance[j] is None:
                distance[j] = distance[i] + 1
                queue.append(j)
    if any(d is None for d in distance):
        raise ValueError('a declared target is unreachable')
    return [Fraction(d, 100) for d in distance]


def analyze():
    if sha(PRIOR) != PRIOR_SHA:
        raise ValueError('previous post-hoc report checksum differs')
    prior = json.loads(PRIOR.read_text())
    _, plans, units, _ = load_inputs()  # checks the frozen plans and seed sets
    summary, witnesses = {}, {}
    for cohort, folders in units.items():
        summary[cohort], witnesses[cohort] = {}, {}
        for context in CONTEXTS:
            plan = plans[context]
            states, base, targets = plan['states'], plan['baseline'], plan['targets']
            costs = nominal_costs(states, base)
            previous = {r['seed']: r for r in prior['results'][cohort][context]['records']}
            if set(previous) != set(folders):
                raise ValueError('archived scene identities differ')
            counts, max_error, rows = Counter(), 0., []
            for seed, folder in sorted(folders.items()):
                manifest_path = folder / 'manifest.json'
                manifest = json.loads(manifest_path.read_text())
                result_path = folder / 'results.json'
                raw_rel = f'jaxnav_raw/{context}_2/seed_{seed}.json'
                raw_path = folder / raw_rel
                if (sha(result_path) != manifest['files']['results.json']
                        or sha(raw_path) != manifest['files'][raw_rel]
                        or sha(result_path) != previous[seed]['result_sha256']
                        or sha(manifest_path) != previous[seed]['manifest_sha256']):
                    raise ValueError('archive, manifest or previous evidence differs')
                saved = json.loads(result_path.read_text())[context]
                raw = json.loads(raw_path.read_text())
                if (raw.get('seed') != seed or raw.get('scene') != context
                        or raw.get('states') != states or len(raw.get('values', [])) != len(states)
                        or len(raw.get('costs', [])) != len(states)
                        or any(abs(float(c)-float(a)) > 1e-12 for c,a in zip(costs, raw['costs']))):
                    raise ValueError('raw scene or costs differ from fixed plan')
                view = saved['views']['restricted']['decision']
                e, y = view['experiments'], view['means']
                if (len(e) != 12 or not set(e).issubset(plan['accessible'])
                        or any(r != 0 for r in view['radii']) or len(y) != len(e)):
                    raise ValueError('observation design or radii differ')
                # Construct intervals from probe means, without the reference vector.
                intervals = exact_intervals(states, plan['features'], e, y, plan['eta'], base, targets, costs)
                value = [_fraction(v) for v in raw['values']]
                if any(abs(float(_fraction(y[k])-value[i])) > TOL for k,i in enumerate(e)):
                    raise ValueError('recorded probes and deterministic reference differ')
                selection = view['selection']
                chosen = selection['conditioned']
                if (selection['conditioned_status'] != 'feasible' or selection['authorized'] is not False
                        or chosen != selection['affine'] or chosen != previous[seed]['selected']):
                    raise ValueError('archived decision differs')
                if chosen not in intervals or intervals[chosen][0] + Fraction(1, 10**8) < max(v[0] for v in intervals.values()):
                    raise ValueError('archived decision does not maximize the exact lower bound')
                archived = {r['target']: r for r in selection['intervals']}
                if set(archived) != set(targets) or len(archived) != len(selection['intervals']):
                    raise ValueError('target interval set is incomplete')
                for target, (low, high) in intervals.items():
                    row = archived[target]
                    if row['status'] != 'feasible' or not math.isfinite(row['lower']) or not math.isfinite(row['upper']):
                        raise ValueError('archived interval is not finite and feasible')
                    error = max(abs(float(low)-row['lower']), abs(float(high)-row['upper']))
                    max_error = max(max_error, error)
                    if error > TOL:
                        raise ValueError('graph projection and archived LP disagree')
                tested = set(e) & set(targets)
                if chosen not in e:
                    counts['untested'] += 1
                    margin = intervals[chosen][0] - max(intervals[t][1] for t in tested)
                    actual = value[chosen]-costs[chosen]-max(value[t]-costs[t] for t in tested)
                    counts['strict_over_all_tested'] += margin > Fraction(1, 10**8)
                    counts['positive_lower'] += intervals[chosen][0] > Fraction(1, 10**8)
                    counts['observed_beats_all_tested'] += actual > Fraction(1, 10**8)
                    rows.append({'seed': seed, 'selected': chosen, 'exact_margin': str(margin),
                                 'result_sha256': sha(result_path), 'manifest_sha256': sha(manifest_path)})
                counts['views'] += 1
            expected = prior['results'][cohort][context]['summary']
            for actual, old in [('views','scenes'), ('untested','untested_proposals'),
                                ('strict_over_all_tested','strict_over_all_tested'),
                                ('positive_lower','positive_lower'), ('observed_beats_all_tested','observed_beats_all_tested')]:
                if counts[actual] != expected[old]:
                    raise ValueError('recomputed group counts differ from earlier report')
            summary[cohort][context] = {'views': counts['views'], 'untested': counts['untested'],
                'strict_over_all_tested': counts['strict_over_all_tested'], 'positive_lower': counts['positive_lower'],
                'observed_beats_all_tested': counts['observed_beats_all_tested'],
                'max_float_lp_difference': max_error}
            witnesses[cohort][context] = rows
    sources = [Path(__file__), ROOT/'scripts/replay_jaxnav_bandit_budgets.py',
               ROOT/'scripts/analyze_jaxnav_amortized_baseline.py']
    return {'status': 'complete', 'prior_sha256': PRIOR_SHA,
            'sources_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sources},
            'method': 'exact rational Floyd-Warshall for two-block additive observation constraints',
            'scope': ('post-hoc arithmetic on archived decimal inputs; no simulation, proof of H3 or '
                      'physical provenance, simultaneous or selection-conditional guarantee'),
            'summary': summary, 'witnesses': witnesses}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or any(output.is_relative_to(ROOT / p) for p in ('outputs', 'imports')):
        raise ValueError('output must be new and outside protected archives')
    data = analyze()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps(data['summary'], indent=2))


if __name__ == '__main__':
    main()

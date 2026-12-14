#!/usr/bin/env python3
"""Post-submission exploratory same-observation CORA versus phase-OLS control.

This never runs RAGE or any adaptive experimental design. Both selectors use
exactly the same first 256 paired episode columns for the same 11 organizations.
Reference episodes are kept out of the decision function.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from cora.reconfiguration.physical import NativeAdapter, hoeffding_radius
from cora.reconfiguration.confirmatory_analysis import paired_scene_bootstrap
from cora.benchmarks.rage import experimental_coordinates
from replay_brasier_external_baselines import paired_radius
from run_decision_probe_campaign import choose
from analyze_brasier_external_cohort import audit

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('conditioned', 'same_observation_ols')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def choose_from_same_observations(features, costs, baseline, targets, experiments, observations):
    """Selectors see only observations for permitted experiments, never references."""
    x = np.asarray(features, float)
    cost = np.asarray(costs, float)
    targets, experiments = list(map(int, targets)), list(map(int, experiments))
    y = np.asarray(observations, float)
    if (x.ndim != 2 or cost.shape != (len(x),) or len(experiments) != 11 or
        len(set(experiments)) != 11 or baseline not in experiments or baseline not in targets or
        not set(experiments) <= set(range(len(x))) or not set(targets) <= set(range(len(x))) or
        y.shape != (11, 256) or not np.isfinite(y).all() or np.any((y < 0) | (y > 1))):
        raise ValueError('Invalid geometry or same-observation bank')
    means = y.mean(axis=1)
    radius = hoeffding_radius(0., 1., 256, .05 / 11)
    result = choose(x, experiments, means, np.full(11, radius), cost,
                    int(baseline), targets, .1)
    # With equal repetitions this is exactly pooled OLS on all 2,816 rows.
    coordinates = experimental_coordinates(x, experiments, targets)
    theta = np.linalg.lstsq(coordinates[experiments], means, rcond=None)[0]
    scores = coordinates @ theta - cost
    selected = targets[int(np.argmax(scores[targets]))]
    return {'conditioned': int(result['conditioned']), 'same_observation_ols': int(selected),
            'cora_status': result['conditioned_status'],
            'ols_rank': int(np.linalg.matrix_rank(coordinates[experiments])),
            'experimental_dimension': int(coordinates.shape[1]),
            'queries_per_method': 11 * 256, 'experiments': experiments,
            'scope': 'OLS selection on CORA observations; not RAGE acquisition or stopping rule'}


def run(addendum_path, protocol_path, input_root, output):
    ap, pp = Path(addendum_path), Path(protocol_path)
    spec, protocol = json.loads(ap.read_text()), json.loads(pp.read_text())
    if (spec.get('stage') != 'after submission, before inspecting final data' or
        spec.get('primary_protocol_sha256') != digest(pp)):
        raise ValueError('Addendum or primary protocol mismatch')
    for path, sha in {**protocol['sources_sha256'], **spec['sources_sha256']}.items():
        if digest(ROOT / path) != sha:
            raise ValueError('Scientific or analysis source differs from seal: ' + path)
    report = audit(pp, Path(input_root))
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    rows = []
    for context, seeds in protocol['seeds'].items():
        for seed in seeds:
            folder = Path(input_root) / str(seed)
            manifest = json.loads((folder / 'manifest.json').read_text())
            adapter = NativeAdapter({'domain': 'brasier', 'context': context, 'controller': 'scripted_fixed'},
                {'gamma': 1., 'horizon': {'brasier': 120}, 'edit_cost': .25, 'chunk_steps': 120}, seed)
            if ([list(v) for v in adapter.states] != manifest['states'] or
                not np.array_equal(adapter.features, manifest['features']) or
                not np.allclose(adapter.costs, manifest['costs'], atol=1e-12, rtol=0.) or
                adapter.assignments.tolist() != manifest['assignments']):
                raise ValueError('Public metadata mismatch')
            with np.load(folder / 'banks.npz', allow_pickle=False) as data:
                experiments = data['observations_indices'].tolist()
                observations = data['observations_normalized_return'][:, :256].copy()
                selected = choose_from_same_observations(adapter.features, adapter.costs, adapter.baseline,
                                                          adapter.targets, experiments, observations)
                reference = data['reference_normalized_return'].copy()
            costs = np.asarray(adapter.costs)
            if abs(float(costs[adapter.baseline])) > 1e-12:
                raise ValueError('Baseline is expected to have zero reconfiguration cost')
            means = reference.mean(axis=1); net = means - costs
            scores = {}
            for method in METHODS:
                index = selected[method]
                gain = float(net[index] - net[adapter.baseline])
                # Separate gain family: 80 territories x 2 selectors.
                radius = 0. if index == adapter.baseline else paired_radius(
                    reference[index], reference[adapter.baseline], .01 / (80 * 2))
                scores[method] = {'selected_index': index, 'gain': gain,
                    'gain_interval_reference_only': [gain - radius, gain + radius],
                    'harm': 'harmful' if gain + radius < 0 else ('not_harmful' if gain - radius >= 0 else 'uncertain'),
                    'status_quo': bool(index == adapter.baseline), 'selected_untested': bool(index not in experiments)}
            i, j = selected['conditioned'], selected['same_observation_ols']
            # regret(CORA) - regret(OLS) = net(OLS) - net(CORA); oracle cancels.
            difference = float(net[j] - net[i])
            radius = 0. if i == j else paired_radius(reference[j], reference[i], .01 / 80)
            rows.append({'context': context, 'seed': seed, 'decisions': selected, 'scores': scores,
                         'paired_regret_cora_minus_ols': {'point': difference,
                                                          'reference_interval': [difference - radius, difference + radius]}})
            print(context, seed, flush=True)
    summary = {}
    for context in protocol['seeds']:
        group = [r for r in rows if r['context'] == context]
        intervals = np.array([r['paired_regret_cora_minus_ols']['reference_interval'] for r in group])
        paired = paired_scene_bootstrap(intervals[:, 0], intervals[:, 1], family_size=2, seed=551246,
                                       repetitions=20000, alpha_scene=.04, alpha_reference=.01)
        paired['point_mean'] = float(np.mean([r['paired_regret_cora_minus_ols']['point'] for r in group]))
        summary[context] = {'paired_cora_minus_ols': paired,
            'methods': {name: {'n': len(group), 'status_quo': sum(r['scores'][name]['status_quo'] for r in group),
                               'selected_untested': sum(r['scores'][name]['selected_untested'] for r in group),
                               'harm_counts': {category: sum(r['scores'][name]['harm'] == category for r in group)
                                               for category in ('harmful','not_harmful','uncertain')}}
                        for name in METHODS}}
    result = {'stage': 'post-submission secondary exploratory analysis, not a RAGE run',
              'addendum_sha256': digest(ap), 'primary_protocol_sha256': digest(pp),
              'summary': summary, 'scenes': rows,
              'caveats': ['Shared 11 x 256 observations isolate the selection rule, conditional on the fixed acquisition plan.',
                          'OLS is the phase estimator shared with RAGE; no RAGE active sampling or stopping guarantee.',
                          'H3=.1 is assumed, not independently calibrated. Reference intervals require bounded support and iid episode keys.',
                          'Bootstrap is approximate over territories; the separate gain and regret families do not imply a joint 99% guarantee.',
                          'No general individual-trajectory safety or population equivalence conclusion.']}
    (out / 'results.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--addendum', required=True, type=Path)
    parser.add_argument('--protocol', required=True, type=Path)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    run(args.addendum, args.protocol, args.input, args.output)

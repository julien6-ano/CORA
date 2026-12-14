"""Audit the recorded JaxNav design inputs and partial data-budget ceilings.

This is accounting of historical evidence, not an experiment or a fair-budget
comparison.  All outputs are written outside the archived inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEEP = ROOT / 'outputs/jaxnav-deep-frozen-root-20261205'
EXTERNAL = ROOT / 'configs/external_baseline_jaxnav_v2_seal.json'
PILOT = ROOT / 'outputs/prospective_grid5000/cora-prospective-pilot64-20261205-a/remote/output'
BANDIT = ROOT / 'experiments/jaxnav_bandit_budget_posthoc_v3/report.json'
PREVIOUS = ROOT / 'experiments/jaxnav_amortized_accessible_posthoc_v6/report.json'
CONTEXTS = ('isolated', 'shared')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def audited_path(base, relative, expected):
    """Resolve an archive member and enforce its recorded checksum."""
    path = (base / relative).resolve()
    if not path.is_relative_to(base.resolve()) or not path.is_file() or digest(path) != expected:
        raise ValueError(f'missing, unsafe or modified artifact {relative}')
    return path


def ceiling(calibration, design, decision, scenarios, nominal):
    """Necessary feasibility of data ceiling given charged known lower bounds.

    Other CORA costs and all baseline preparation costs remain unknown. A
    feasible result is deliberately labelled *not excluded*, never certified.
    """
    for key, x in [('calibration', calibration), ('design', design),
                   ('decision', decision), ('scenarios', scenarios), ('nominal', nominal)]:
        if type(x) is not int or x < 0 or (key == 'scenarios' and x == 0):
            raise ValueError(f'invalid {key}')
    required = calibration + design + scenarios * decision
    budget = scenarios * nominal
    return {'scenarios': scenarios, 'ceiling_per_decision': nominal,
            'ceiling_total': budget, 'known_cora_data_lower_bound': required,
            'remaining_after_known_minimum': max(0, budget - required),
            'deficit_against_known_minimum': max(0, required - budget),
            'status': 'excluded' if required > budget else 'not_excluded'}


def minimum_decisions(calibration, design, decision, nominal):
    for value in (calibration, design, decision, nominal):
        if type(value) is not int or value < 0:
            raise ValueError('invalid count')
    if nominal <= decision:
        return None if calibration + design else 1
    preparation = calibration + design
    return max(1, (preparation + nominal - decision - 1) // (nominal - decision))


def assess_context(context, protocol, pilot_manifest, calibration_seeds, final_seeds):
    plan = protocol['plans'][f'jaxnav/{context}/restricted']
    pilots = plan['pilot_scene_seeds']
    accessible = plan['accessible']
    if (len(pilots) != 2 or len(set(pilots)) != len(pilots)
            or any(type(s) is not int for s in pilots)
            or set(pilots) & set(calibration_seeds) or set(pilots) & set(final_seeds)
            or len(accessible) != 18 or len(set(accessible)) != len(accessible)
            or any(type(i) is not int or not 0 <= i < len(plan['states']) for i in accessible)):
        raise ValueError('invalid pilot scenes, access or separation')
    files = plan['pilot_inputs']
    if len(files) != len(pilots):
        raise ValueError('pilot inputs are incomplete')
    seen, units, all_values = set(), [], 0
    for relative, expected in sorted(files.items()):
        scene_path = audited_path(ROOT, relative, expected)
        if not scene_path.is_relative_to(PILOT.resolve()):
            raise ValueError('unexpected pilot location')
        scene_rel = str(scene_path.relative_to(PILOT))
        if pilot_manifest['artifacts_sha256'].get(scene_rel) != expected:
            raise ValueError('pilot manifest and protocol disagree')
        scene = read_json(scene_path)
        seed = scene.get('scene_seed')
        if (seed not in pilots or seed in seen or scene.get('domain') != 'jaxnav'
                or scene.get('context') != context or scene.get('accessible') != accessible
                or scene.get('states') != plan['states']
                or scene.get('features') != plan['features'] or scene.get('targets') != plan['targets']
                or scene.get('baseline') != plan['baseline'] or scene['metadata'].get('stage') != 'pilot'):
            raise ValueError('pilot identity or design mismatch')
        raw = PILOT / 'jaxnav_raw' / f'{context}_2' / f'seed_{seed}'
        seal_relative = str((raw / 'COMPLETED.json').relative_to(PILOT))
        seal_hash = pilot_manifest['artifacts_sha256'].get(seal_relative)
        seal_path = audited_path(PILOT, seal_relative, seal_hash)
        seal = read_json(seal_path)
        if (seal.get('format') != 'cora-conditioned-native-v1' or seal.get('scene') != context
                or seal.get('seed') != seed or seal.get('role') != 'pilot'
                or seal.get('episodes') != len(scene['states'])):
            raise ValueError('invalid native pilot seal')
        # The sealed raw values must match the view actually consumed by the
        # planning code; one native organization return is charged once.
        values_path = audited_path(raw, 'values.json', seal['files']['values.json'])
        if pilot_manifest['artifacts_sha256'].get(str(values_path.relative_to(PILOT))) != digest(values_path):
            raise ValueError('native pilot values disagree with the pilot manifest')
        values = read_json(values_path)
        if (values.get('seed') != seed or values.get('scene') != context
                or values.get('role') != 'pilot' or values.get('states') != scene['states']
                or values.get('values') != scene['reference_means']
                or len(values['values']) != seal['episodes']):
            raise ValueError('pilot returns disagree with the native record')
        seen.add(seed)
        all_values += seal['episodes']
        units.append({'seed': seed, 'scene_sha256': expected,
                      'native_seal_sha256': digest(seal_path),
                      'native_values_sha256': digest(values_path),
                      'accessible_values_read_by_plan': len(accessible),
                      'native_organization_returns_recorded': seal['episodes']})
    if seen != set(pilots):
        raise ValueError('missing pilot seeds')
    return {'input_data_values_used_by_plan': len(accessible) * len(pilots),
            'all_pilot_organization_returns_recorded': all_values,
            'units': units}


def build_report():
    previous, bandit = read_json(PREVIOUS), read_json(BANDIT)
    final = read_json(DEEP / 'configs/jaxnav_deep_final_seal.json')
    cal = read_json(DEEP / 'configs/jaxnav_deep_calibration_seal.json')
    external = read_json(EXTERNAL)
    if (digest(DEEP / 'configs/jaxnav_deep_final_seal.json') != previous['final_seal_sha256']
            or digest(DEEP / 'configs/jaxnav_deep_calibration_seal.json') != previous['calibration_seal_sha256']
            or digest(EXTERNAL) != previous['external_seal_sha256']
            or bandit.get('status') != 'complete' or bandit.get('stage') != 'explore'
            or bandit.get('prior_report_sha256') != digest(PREVIOUS)):
        raise ValueError('historical analysis, seals or bandit report changed')
    protocol_file = audited_path(DEEP, final['protocol'], final['protocol_sha256'])
    if external['protocol_sha256'] != final['protocol_sha256']:
        raise ValueError('historical cohorts use different protocols')
    protocol = read_json(protocol_file)
    design_code = DEEP / 'scripts/freeze_decision_probe_plans.py'
    if digest(design_code) != protocol['sources']['scripts/freeze_decision_probe_plans.py']:
        raise ValueError('design source differs from the frozen protocol')
    pilot_manifest = read_json(PILOT / 'manifest.json')
    if (pilot_manifest.get('status') != 'complete'
            or digest(PILOT / 'manifest.json') != protocol['development_pilot_manifest_sha256']):
        raise ValueError('pilot manifest is incomplete or modified')
    cal_seeds, final_seeds, ext_seeds = (cal['assessment_seeds'], final['assessment_seeds'],
                                          external['assessment_seeds'])
    if (len(cal_seeds) != 80 or len(final_seeds) != 200 or len(ext_seeds) != 200
            or len(set(cal_seeds)) != len(cal_seeds)
            or len(set(final_seeds)) != len(final_seeds) or len(set(ext_seeds)) != len(ext_seeds)
            or set(cal_seeds) & set(final_seeds) or set(cal_seeds) & set(ext_seeds)
            or set(final_seeds) & set(ext_seeds)):
        raise ValueError('historical scene sets overlap or are incomplete')
    scenarios = bandit.get('scenarios', {})
    expected_scenarios = {f'{cohort}/{context}/{budget}/{method}'
        for cohort in ('deep', 'external') for context in CONTEXTS
        for budget in (16, 18, 20) for method in ('capped_rage', 'alieva_single_phase')}
    if set(scenarios) != expected_scenarios:
        raise ValueError('incomplete bandit comparison family')
    for name, row in scenarios.items():
        cohort, context, budget_text, _ = name.split('/')
        records = row['records']
        archived = previous['cohorts'][cohort][context]['records']
        if (len(records) != len(archived) or len({r['seed'] for r in records}) != len(archived)
                or {r['seed'] for r in records} != {r['seed'] for r in archived}
                or any(len(r['queries']) != int(budget_text) for r in records)):
            raise ValueError('bandit decision calls or scene coverage mismatch')
    results = {}
    for context in CONTEXTS:
        data = assess_context(context, protocol, pilot_manifest, cal_seeds, final_seeds + ext_seeds)
        group = previous['cohorts']['deep'][context]
        if (group['h3_calibration_catalogs'] != len(cal_seeds)
                or group['h3_calibration_return_count_per_context'] != len(cal_seeds) * len(protocol['plans'][f'jaxnav/{context}/restricted']['states'])
                or group['cora_tests_per_scene'] != 12):
            raise ValueError('historical calibration or decision counts changed')
        calibration = group['h3_calibration_return_count_per_context']
        design, decision = data['input_data_values_used_by_plan'], group['cora_tests_per_scene']
        rows = [ceiling(calibration, design, decision, n, budget)
                for n in (200, 400) for budget in (12, 16, 18, 20)]
        results[context] = {**data, 'calibration_returns': calibration,
                            'decision_returns_per_scene': decision, 'ceilings': rows,
                            'minimum_decisions_to_fit_known_costs': {
                                str(b): minimum_decisions(calibration, design, decision, b)
                                for b in (12, 16, 18, 20)}}
    return {'format': 'cora-jaxnav-design-budget-audit-v1',
            'status': 'complete',
            'sources': {'script_sha256': digest(Path(__file__)), 'pilot_manifest_sha256': digest(PILOT / 'manifest.json'),
                        'frozen_protocol_sha256': digest(protocol_file), 'design_source_sha256': digest(design_code),
                        'previous_report_sha256': digest(PREVIOUS), 'bandit_report_sha256': digest(BANDIT)},
            'scope': ('Historical data counting only, not a new experiment or a complete-resource comparison. '
                      'Charge the design inputs and the H3 calibration once per context, amortized over the '
                      'specified number of decisions. Their reuse across cohorts is a hypothesis; they are '
                      'not shared across contexts. Additional preparation, baseline preparation, compute, '
                      'physical transitions and oracle reference costs are excluded or unknown. Neither '
                      'feasibility nor the marginal H3 guarantee is established for all decisions.'),
            'contexts': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    if any(out.is_relative_to(path.resolve()) for path in (ROOT / 'outputs', ROOT / 'imports')):
        raise ValueError('archived outputs and imports are read-only')
    if out.exists():
        raise FileExistsError('refusing to overwrite an existing report')
    data = build_report()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(out)


if __name__ == '__main__':
    main()

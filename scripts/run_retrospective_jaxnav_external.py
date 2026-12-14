#!/usr/bin/env python3
"""Post-hoc new baselines against the sealed 200-scene JaxNav comparison.

The archived external analysis supplies CORA's already recorded 12-, 100-,
and 256-query selections. The driver never recomputes CORA, or gives a selector
unqueried deterministic catalogue values. Every result is post hoc.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from cora.benchmarks.conservative_linear import run_conservative_linear
from cora.benchmarks.organization_rl import run_organization_rl
from cora.reconfiguration.prospective_jaxnav import swap_paths
from cora.reconfiguration.retrospective_baselines import (
    evaluate_selection, jaxnav_observer, run_selector,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CAMPAIGN = ROOT / 'outputs/external-baseline-jaxnav-v2-20261205'
METHODS = ('q_learning', 'ppo', 'conservative_linear')
DEFAULT_SEED = 20261212
GROUPS = (('restricted', 12), ('full', 100), ('full', 256))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _checked(path, expected):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or sha256(path) != expected:
        raise ValueError(f'Missing or modified sealed artifact: {path}')
    return path


def _within(root, relative):
    rel = Path(relative)
    if rel.is_absolute() or '..' in rel.parts:
        raise ValueError('Unsafe archived path')
    resolved = (root / rel).resolve(strict=True)
    if not resolved.is_relative_to(root.resolve()) or not resolved.is_file():
        raise ValueError('Archived path is outside workspace')
    return resolved


def _seed(master, context, scene_seed, method):
    # Use the same algorithm seed across the access/budget views of one scene.
    raw = f'cora-jaxnav-external-retrospective-v1/{master}/{context}/{scene_seed}/{method}'.encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], 'big')


def load_archive(campaign, workspace=ROOT):
    """Verify historical seals, audited aggregate, and per-scene result hashes."""
    campaign, workspace = Path(campaign).resolve(strict=True), Path(workspace).resolve(strict=True)
    state_path = campaign / 'state.json'
    state = json.loads(state_path.read_text())
    if state.get('stage') != 'complete':
        raise ValueError('Historical external campaign is incomplete')
    seal_path = _within(workspace, state['seal'])
    _checked(seal_path, state['seal_sha256'])
    seal = json.loads(seal_path.read_text())
    if seal.get('format') != 'cora-external-baseline-jaxnav-v1':
        raise ValueError('Unexpected external-comparison seal')
    _checked(campaign / 'snapshot.tar.gz', state['snapshot_sha256'])
    protocol_path = _within(workspace, seal['protocol'])
    _checked(protocol_path, seal['protocol_sha256'])
    if state['protocol_sha256'] != seal['protocol_sha256']:
        raise ValueError('Protocol hash differs between state and seal')
    spec_path = _within(workspace, seal['comparison_spec'])
    _checked(spec_path, seal['comparison_spec_sha256'])
    protocol = json.loads(protocol_path.read_text())
    spec = json.loads(spec_path.read_text())
    seeds = seal['assessment_seeds']
    if (not seeds or len(set(seeds)) != len(seeds) or state['seeds'] != seeds
            or spec['cohort']['scenes_per_context_target'] != len(seeds)):
        raise ValueError('Frozen external cohort identity mismatch')
    if int(spec['restricted_budget_12']['budget']) != 12 or int(spec['full_budget_100']['budget']) != 100:
        raise ValueError('Unexpected historical budgets')

    audit = json.loads((campaign / 'audit.json').read_text())
    analysis_audit = json.loads((campaign / 'external-analysis-audit.json').read_text())
    if (audit.get('status') != 'passed' or analysis_audit.get('status') != 'passed'
            or audit.get('seal_sha256') != state['seal_sha256']
            or analysis_audit.get('seal_sha256') != state['seal_sha256']
            or audit.get('unit_count') != len(seeds)
            or analysis_audit.get('scene_count') != len(seeds)):
        raise ValueError('Historical cohort or external-analysis audit not passed')
    analysis_path = _checked(campaign / 'external-analysis.json', analysis_audit['analysis_sha256'])
    analysis = json.loads(analysis_path.read_text())
    if analysis.get('seal_sha256') != state['seal_sha256'] or analysis.get('failures'):
        raise ValueError('Historical external analysis contains failures or a different seal')
    contexts = spec['cohort']['contexts']
    expected = {(context, int(seed), access, budget)
                for context in contexts for seed in seeds for access, budget in GROUPS}
    historical = {}
    for context in contexts:
        for access, budget in GROUPS:
            group = f'{context}/{access}_{budget}'
            for row in analysis['records'][group]:
                key = (context, int(row['seed']), access, budget)
                if key not in expected or key in historical or 'cora' not in row['methods']:
                    raise ValueError('Duplicate, missing, or unexpected archived CORA decision')
                historical[key] = row['methods']['cora']
    if set(historical) != expected:
        raise ValueError('Missing archived CORA decisions')

    unit_results = {}
    for path in (campaign / 'retrieved').rglob('status.json'):
        status = json.loads(path.read_text())
        seed = status.get('seed')
        if (type(seed) is not int or seed not in seeds or seed in unit_results
                or status.get('domain') != 'jaxnav' or status.get('status') != 'complete'
                or status.get('seal_sha256') != state['seal_sha256']
                or status.get('protocol_sha256') != seal['protocol_sha256']
                or status.get('source_integrity_after_execution') != 'verified'):
            raise ValueError('Invalid or duplicate historical unit')
        manifest_path = path.parent / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        result_path = _checked(path.parent / 'results.json', manifest['files']['results.json'])
        data = json.loads(result_path.read_text())
        unit_results[seed] = {'data': data, 'path': str(result_path.resolve()),
                              'sha256': manifest['files']['results.json'],
                              'unit_manifest_sha256': sha256(manifest_path),
                              'unit_status_sha256': sha256(path)}
    if set(unit_results) != set(seeds):
        raise ValueError(f'Missing historical unit results: {len(set(seeds) - set(unit_results))}')

    views = {}
    for key in sorted(expected):
        context, scene_seed, access, budget = key
        unit = unit_results[scene_seed]
        plan = protocol['plans'][f'jaxnav/{context}/{access}']
        data = unit['data'][context]
        refs = np.asarray(data['reference'], dtype=float)
        n = len(plan['states'])
        if refs.shape != (n,) or not np.isfinite(refs).all():
            raise ValueError('Invalid deterministic reference vector')
        costs = np.asarray(swap_paths(plan['states'])['costs'], dtype=float)
        if costs.shape != (n,) or not np.isfinite(costs).all():
            raise ValueError('Invalid frozen path costs')
        archived = historical[key]
        cora = int(archived['selected'])
        queries = archived['queries']
        if (len(queries) != budget or cora not in plan['targets']
                or any(type(q['index']) is not int or q['index'] not in plan['accessible']
                       or not np.isclose(q['value'], refs[q['index']], rtol=0, atol=1e-6)
                       or q['step'] != i for i, q in enumerate(queries))):
            raise ValueError('Historical CORA query or budget mismatch')
        if access == 'restricted':
            original = data['views']['restricted']['decision']['selection']['conditioned']
            if int(original) != cora:
                raise ValueError('Historical restricted CORA selection mismatch')
        scene = {'format': 'cora-prospective-scene-v1', 'domain': 'jaxnav',
                 'context': context, 'scene_seed': scene_seed,
                 'features': plan['features'], 'costs': costs.tolist(),
                 'baseline': plan['baseline'], 'accessible': plan['accessible'],
                 'targets': plan['targets'], 'experiments': [q['index'] for q in queries],
                 'reference_means': refs.tolist(),
                 'metadata': {'access': access, 'prefix': budget,
                              'reference_radii': [0.] * n,
                              'reference_kind': 'deterministic fixed-scene rollout; cached catalogue'}}
        ev = evaluate_selection(scene, cora, cora)
        if (not np.isclose(archived['regret'], ev['cora_regret'], rtol=0, atol=1e-6)
                or not np.isclose(archived['gain'], ev['cora_gain'], rtol=0, atol=1e-6)):
            raise ValueError('Historical CORA score differs from archived evaluator')
        views[key] = {'scene': scene, 'cora_selected': cora, 'unit': unit}
    return state, seal, analysis_audit, views


def _source_code_hashes():
    return {str(p.relative_to(ROOT)): sha256(p) for p in (
        ROOT / 'src/cora/benchmarks/organization_rl.py',
        ROOT / 'src/cora/benchmarks/conservative_linear.py',
        ROOT / 'src/cora/reconfiguration/retrospective_baselines.py',
        ROOT / 'src/cora/reconfiguration/prospective_jaxnav.py',
        Path(__file__).resolve())}


def _replay_loaded(campaign, archive, *, master_seed, scene_seed_filter):
    state, seal, audit, views = archive
    if scene_seed_filter is not None:
        if scene_seed_filter not in seal['assessment_seeds']:
            raise ValueError('Scene seed is absent from the sealed cohort')
        views = {k: v for k, v in views.items() if k[1] == scene_seed_filter}
    records = []
    for key, view in sorted(views.items()):
        context, scene_seed, access, budget = key
        scene = view['scene']
        for method in METHODS:
            runner = run_conservative_linear if method == 'conservative_linear' else (
                lambda public, observe, budgets, seed, cfg, name=method:
                    run_organization_rl(name, public, observe, budgets, seed, cfg))
            seed = _seed(master_seed, context, scene_seed, method)
            selection = run_selector(scene, runner, jaxnav_observer(scene), seed=seed, config={})
            evaluation = evaluate_selection(scene, selection['selected_index'], view['cora_selected'])
            unit = view['unit']
            records.append({'domain': 'jaxnav', 'context': context, 'scene_seed': scene_seed,
                            'access': access, 'historical_budget': budget,
                            'method': method, 'algorithm_seed': seed,
                            'cora_selected': view['cora_selected'], 'cora_adoption_authorized': False,
                            'source_kind': 'external_jaxnav_unit', 'scene_sha256': unit['sha256'],
                            'source_path': unit['path'], 'unit_manifest_sha256': unit['unit_manifest_sha256'],
                            'unit_status_sha256': unit['unit_status_sha256'],
                            'selector': selection, 'evaluation': evaluation,
                            # This appears only in the output, after the selector returns.
                            'evaluation_inputs': {'reference_means': scene['reference_means'],
                                                  'costs': scene['costs'], 'targets': scene['targets'],
                                                  'baseline': scene['baseline'], 'reference_radii': [0.] * len(scene['costs'])}})
    return {'format': 'cora-retrospective-external-jaxnav-results-v1',
            'scope': 'post-hoc comparisons on inspected scenes; no new confirmatory cohort',
            'source': {'campaign_state_sha256': sha256(campaign / 'state.json'),
                       'seal_sha256': state['seal_sha256'],
                       'external_analysis_sha256': audit['analysis_sha256'],
                       'master_seed': master_seed, 'scene_seed_filter': scene_seed_filter,
                       'original_cora_recomputed': False,
                       'jaxnav_cached_rollouts': True,
                       'cora_scope': 'historical conditional suggestions, not authorized deployment',
                       'resource_scope': 'equal decision queries; prior calibration and historical wall times not equalized',
                       'verification_scope': 'seal, protocol, cohort audits, audited analysis hash, status and per-unit results hashes; all raw unit artifacts not rehashed',
                       'algorithm_configuration': {}, 'source_code_sha256': _source_code_hashes()},
            'records': records}


def replay(campaign, workspace=ROOT, *, master_seed=DEFAULT_SEED, scene_seed_filter=None):
    if type(master_seed) is not int or master_seed < 0:
        raise ValueError('A nonnegative integer master seed is required')
    if scene_seed_filter is not None and (type(scene_seed_filter) is not int or scene_seed_filter < 0):
        raise ValueError('A nonnegative integer scene seed is required')
    campaign, workspace = Path(campaign), Path(workspace)
    archive = load_archive(campaign, workspace)
    return _replay_loaded(campaign, archive, master_seed=master_seed, scene_seed_filter=scene_seed_filter)


def _deterministic_part(value):
    """Drop measured resource usage only, preserving every scientific output."""
    if isinstance(value, dict):
        variable = {'wall_seconds', 'cpu_seconds', 'process_peak_rss_kib'}
        return {key: _deterministic_part(item) for key, item in value.items() if key not in variable}
    if isinstance(value, list):
        return [_deterministic_part(item) for item in value]
    return value


def _update_state(path, state):
    """Atomically publish a durable status without replacing a result file."""
    tmp = path.with_name(path.name + '.partial')
    with tmp.open('x', encoding='utf-8') as handle:
        json.dump(state, handle, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _verified_unit(output, campaign, workspace, *, master_seed, scene_seed, archive=None):
    """Verify a completed unit and deterministically replay its cached queries.

    This read-only audit is explicit. Failed or ambiguous units are never
    resumed; the caller must investigate them and choose a new output path.
    """
    if scene_seed is None:
        raise ValueError('Verification requires the original --scene-seed')
    output = Path(output)
    state_path = output.with_name(output.name + '.state.json')
    if not output.is_file() or output.is_symlink() or not state_path.is_file() or state_path.is_symlink():
        raise ValueError('Completed unit and state files are required')
    state = json.loads(state_path.read_text())
    if (state.get('status') != 'complete' or state.get('master_seed') != master_seed
            or state.get('scene_seed') != scene_seed or state.get('output_sha256') != sha256(output)):
        raise ValueError('Unit is failed, ambiguous, altered, or has different settings')
    saved = json.loads(output.read_text())
    if (state.get('source_code_sha256') != _source_code_hashes()
            or state.get('source_code_sha256') != saved.get('source', {}).get('source_code_sha256')):
        raise ValueError('Unit source code changed since execution')
    if archive is None:
        regenerated = replay(campaign, workspace, master_seed=master_seed, scene_seed_filter=scene_seed)
    else:
        regenerated = _replay_loaded(Path(campaign), archive, master_seed=master_seed, scene_seed_filter=scene_seed)
    normalized_replay = json.loads(json.dumps(_deterministic_part(regenerated), allow_nan=False))
    if _deterministic_part(saved) != normalized_replay:
        raise ValueError('Unit differs from deterministic replay or source artifacts changed')
    return state, saved


def verify_existing(output, campaign, workspace, *, master_seed, scene_seed):
    state, saved = _verified_unit(output, campaign, workspace, master_seed=master_seed, scene_seed=scene_seed)
    return {'status': 'verified', 'scene_seed': scene_seed, 'records': len(saved['records']),
            'output_sha256': state['output_sha256']}


def merge_units(directory, campaign, workspace, *, master_seed):
    """Verify and merge exactly one completed unit per sealed scene.

    Every unit is replayed with the current source and matched to its stored
    scientific output; failed, ambiguous, missing or duplicate units abort.
    The historical archive is loaded only once for the complete verification.
    """
    directory = Path(directory).resolve(strict=True)
    if not directory.is_dir():
        raise ValueError('Units path must be a directory')
    archive = load_archive(campaign, workspace)
    expected = set(archive[1]['assessment_seeds'])
    state_paths = sorted(directory.glob('*.json.state.json'))
    if not state_paths:
        raise ValueError('No unit states found')
    seen = set()
    all_records = []
    unit_hashes = []
    source = None
    for state_path in state_paths:
        if state_path.is_symlink() or not state_path.is_file():
            raise ValueError('Unit state must be a regular file')
        status = json.loads(state_path.read_text())
        scene_seed = status.get('scene_seed')
        if type(scene_seed) is not int or scene_seed not in expected or scene_seed in seen:
            raise ValueError('Duplicate or unexpected unit scene')
        seen.add(scene_seed)
        unit = state_path.with_name(state_path.name[:-len('.state.json')])
        state, saved = _verified_unit(unit, campaign, workspace, master_seed=master_seed,
                                      scene_seed=scene_seed, archive=archive)
        if not saved['records'] or any(row['scene_seed'] != scene_seed for row in saved['records']):
            raise ValueError('Unit records do not match its scene seed')
        unit_source = dict(saved['source'])
        unit_source['scene_seed_filter'] = None
        if source is None:
            source = unit_source
        elif unit_source != source:
            raise ValueError('Units have different historical sources or settings')
        all_records.extend(saved['records'])
        unit_hashes.append({'scene_seed': scene_seed, 'output_sha256': state['output_sha256'],
                            'state_sha256': sha256(state_path)})
    if seen != expected:
        raise ValueError(f'Missing sealed scene units: {len(expected - seen)}')
    all_records.sort(key=lambda r: (r['context'], r['scene_seed'], r['access'], r['historical_budget'],
                                    METHODS.index(r['method'])))
    source['merged_units'] = sorted(unit_hashes, key=lambda x: x['scene_seed'])
    return {'format': 'cora-retrospective-external-jaxnav-results-v1',
            'scope': 'post-hoc comparisons on inspected scenes; no new confirmatory cohort',
            'source': source, 'records': all_records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument('--workspace', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--scene-seed', type=int, help='Run one sealed scene as an independently stored unit')
    parser.add_argument('--verify-existing', action='store_true', help='Verify a completed single-scene unit without overwriting it')
    parser.add_argument('--merge-units-dir', type=Path, help='Verify and merge all sealed scene units from this directory')
    args = parser.parse_args()
    if args.merge_units_dir is not None and (args.scene_seed is not None or args.verify_existing):
        raise ValueError('Merging cannot be combined with a scene filter or unit verification')
    if args.output.resolve().is_relative_to(args.campaign.resolve()):
        raise ValueError('Output cannot be placed in archived campaign directory')
    if args.merge_units_dir is not None and args.output.resolve().is_relative_to(args.merge_units_dir.resolve()):
        raise ValueError('Merged output must be outside the unit directory')
    if args.verify_existing:
        print(json.dumps(verify_existing(args.output, args.campaign, args.workspace,
                                         master_seed=args.seed, scene_seed=args.scene_seed)))
        return
    state_path = args.output.with_name(args.output.name + '.state.json')
    partial_path = args.output.with_name(args.output.name + '.partial')
    if any(path.exists() or path.is_symlink() for path in (args.output, state_path, partial_path)):
        raise ValueError('Refusing existing output, partial output, or unit state; no automatic retry')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    state = {'format': 'cora-retrospective-external-jaxnav-unit-state-v1',
             'status': 'running', 'master_seed': args.seed, 'scene_seed': args.scene_seed,
             'campaign': str(args.campaign.resolve()), 'workspace': str(args.workspace.resolve()),
             'operation': 'merge' if args.merge_units_dir is not None else 'replay',
             'units_directory': str(args.merge_units_dir.resolve()) if args.merge_units_dir is not None else None,
             'methods': list(METHODS), 'groups': [list(group) for group in GROUPS],
             'algorithm_configuration': {}, 'source_code_sha256': _source_code_hashes()}
    # Exclusive initial creation prevents concurrent attempts for one unit.
    with state_path.open('x', encoding='utf-8') as handle:
        json.dump(state, handle, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    try:
        if args.merge_units_dir is not None:
            data = merge_units(args.merge_units_dir, args.campaign, args.workspace, master_seed=args.seed)
        else:
            data = replay(args.campaign, args.workspace, master_seed=args.seed, scene_seed_filter=args.scene_seed)
        if data['source']['source_code_sha256'] != state['source_code_sha256'] or _source_code_hashes() != state['source_code_sha256']:
            raise ValueError('Source code changed during unit execution')
        with partial_path.open('x', encoding='utf-8') as handle:
            json.dump(data, handle, indent=2, allow_nan=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        # Hard-link creation fails rather than overwriting if a target appears.
        os.link(partial_path, args.output)
        partial_path.unlink()
        failures = sum(row['selector']['status'] != 'ok' for row in data['records'])
        state.update({'status': 'failed' if failures else 'complete',
                      'records': len(data['records']), 'failures': failures,
                      'output_sha256': sha256(args.output),
                      'campaign_state_sha256': data['source']['campaign_state_sha256'],
                      'seal_sha256': data['source']['seal_sha256'],
                      'external_analysis_sha256': data['source']['external_analysis_sha256']})
        _update_state(state_path, state)
        print(json.dumps({'records': len(data['records']), 'failures': failures, 'output': str(args.output)}))
        if failures:
            raise SystemExit(1)
    except BaseException as error:
        if state['status'] == 'running':
            state.update({'status': 'failed', 'exception_type': type(error).__name__, 'message': str(error)})
            _update_state(state_path, state)
        raise


if __name__ == '__main__':
    main()

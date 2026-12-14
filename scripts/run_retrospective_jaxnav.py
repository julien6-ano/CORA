#!/usr/bin/env python3
"""Post-hoc JaxNav baseline replay against the archived prospective cohort.

This reads sealed historical results and scenes. New selectors receive public
metadata and a guarded deterministic callback, never the scene or reference.
The archived CORA choices are not recomputed. Output must be a new file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from cora.benchmarks.conservative_linear import run_conservative_linear
from cora.benchmarks.organization_rl import run_organization_rl
from cora.reconfiguration.retrospective_baselines import (
    budget_from_scene, evaluate_selection, jaxnav_observer, run_selector,
)


METHODS = ('q_learning', 'ppo', 'conservative_linear')
DEFAULT_SEED = 20261212
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MERGED = ROOT / 'outputs/prospective_grid5000/final-20261205-monitor/merged'
DEFAULT_CONFIG = ROOT / 'configs/prospective_final_v1.json'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _checked_file(path, expected):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or sha256(path) != expected:
        raise ValueError(f'Missing or modified sealed artifact: {path}')
    return path


def _identity(evaluation):
    return (evaluation['context'], int(evaluation['scene_seed']), evaluation['access'])


def _algorithm_seed(master, context, scene_seed, method):
    # Match algorithm seed across the two access views for the same scene.
    raw = f'cora-jaxnav-retrospective-v1/{master}/{context}/{scene_seed}/{method}'.encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], 'big')


def load_archive(merged_dir, config_path):
    """Verify merged/shard digests and load all archived JaxNav scene views."""
    merged_dir, config_path = Path(merged_dir), Path(config_path)
    manifest_path = merged_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('status') != 'complete':
        raise ValueError('Merged assessment is not complete')
    _checked_file(config_path, manifest['config_sha256'])
    config = json.loads(config_path.read_text())
    if config != manifest['config'] or config.get('stage') != 'final':
        raise ValueError('Frozen final configuration does not match the manifest')
    results_path = _checked_file(merged_dir / 'results.json', manifest['artifact_sha256']['results.json'])
    results = json.loads(results_path.read_text())
    expected_seeds = config['scene_seeds']
    contexts = config['jaxnav']['contexts']
    accesses = config['access']
    if (len(set(expected_seeds)) != len(expected_seeds) or not expected_seeds
            or len(set(contexts)) != len(contexts) or len(set(accesses)) != len(accesses)):
        raise ValueError('Frozen final identities are invalid')
    expected = {(c, int(s), a) for c in contexts for s in expected_seeds for a in accesses}
    merged = {}
    for result in results:
        ev = result['evaluation']
        if ev['domain'] != 'jaxnav':
            continue
        key = _identity(ev)
        if key in merged or key not in expected:
            raise ValueError('Duplicate or unexpected JaxNav merged scene')
        merged[key] = result
    if set(merged) != expected:
        raise ValueError('Missing JaxNav merged scenes')

    views = {}
    seen_shards = set()
    for item in manifest['shards']:
        shard = Path(item['path'])
        if item['index'] in seen_shards or not shard.is_dir() or shard.is_symlink():
            raise ValueError('Duplicate or unavailable shard')
        seen_shards.add(item['index'])
        shard_manifest = _checked_file(shard / 'manifest.json', item['manifest_sha256'])
        shard_data = json.loads(shard_manifest.read_text())
        if (shard_data.get('status') != 'complete'
                or shard_data.get('config_sha256') != manifest['config_sha256']
                or shard_data.get('shard', {}).get('index') != item['index']):
            raise ValueError('Shard status, identity, or configuration mismatch')
        for relative, digest in shard_data['artifacts_sha256'].items():
            parts = Path(relative).parts
            if len(parts) != 5 or parts[0] != 'jaxnav' or parts[4] != 'scene.json':
                continue
            if Path(relative).is_absolute() or '..' in parts:
                raise ValueError('Unsafe source path')
            context, seed_text, access = parts[1:4]
            key = (context, int(seed_text), access)
            if key in views or key not in expected:
                raise ValueError('Duplicate or unexpected JaxNav scene file')
            path = _checked_file(shard / relative, digest)
            result_relative = str(Path(relative).with_name('result.json'))
            if result_relative not in shard_data['artifacts_sha256']:
                raise ValueError('Sealed scene lacks its archived result')
            result_path = _checked_file(shard / result_relative, shard_data['artifacts_sha256'][result_relative])
            scene = json.loads(path.read_text())
            result = json.loads(result_path.read_text())
            if (scene.get('format') != 'cora-prospective-scene-v1'
                    or scene.get('domain') != 'jaxnav'
                    or (scene.get('context'), scene.get('scene_seed'), scene.get('metadata', {}).get('access')) != key
                    or budget_from_scene(scene) != config['jaxnav']['prefix']
                    or scene['metadata'].get('stage') != 'final'
                    or result != merged[key]):
                raise ValueError('Scene identity, budget, or merged result mismatch')
            cora = result['selection']['methods']['cora']
            authorized = result['selection'].get('adoption_authorized')
            archived = result['evaluation']['C3']['cora']
            evaluation = evaluate_selection(scene, cora, cora)
            if (type(authorized) is not bool or archived['selected'] != cora
                    or not np.isclose(archived['gain_reference_point'], evaluation['cora_gain'], rtol=0, atol=1e-8)
                    or not np.isclose(archived['regret_reference_point'], evaluation['cora_regret'], rtol=0, atol=1e-8)):
                raise ValueError('Archived CORA selection or reference evaluation mismatch')
            views[key] = {'scene': scene, 'cora_selected': cora, 'cora_adoption_authorized': authorized,
                          'scene_path': str(path.resolve()),
                          'scene_sha256': digest, 'result_sha256': shard_data['artifacts_sha256'][result_relative]}
    if set(views) != expected:
        raise ValueError(f'Missing sealed JaxNav views: {len(expected - set(views))}')
    return manifest, config, views


def replay(merged_dir, config_path, *, master_seed=DEFAULT_SEED):
    """Run each selector per frozen view and return post-hoc records."""
    if type(master_seed) is not int or master_seed < 0:
        raise ValueError('A nonnegative integer master seed is required')
    manifest, config, views = load_archive(merged_dir, config_path)
    records = []
    for key in sorted(views):
        context, scene_seed, access = key
        view = views[key]
        scene = view['scene']
        for method in METHODS:
            if method == 'conservative_linear':
                runner = run_conservative_linear
            else:
                runner = lambda public, observe, budgets, seed, cfg, name=method: run_organization_rl(
                    name, public, observe, budgets, seed, cfg)
            seed = _algorithm_seed(master_seed, context, scene_seed, method)
            selected = run_selector(scene, runner, jaxnav_observer(scene), seed=seed, config={})
            evaluation = evaluate_selection(scene, selected['selected_index'], view['cora_selected'])
            records.append({'domain': 'jaxnav', 'context': context, 'scene_seed': scene_seed,
                            'access': access, 'method': method, 'algorithm_seed': seed,
                            'cora_selected': view['cora_selected'],
                            'cora_adoption_authorized': view['cora_adoption_authorized'],
                            'scene_sha256': view['scene_sha256'],
                            'source_path': view['scene_path'], 'result_sha256': view['result_sha256'],
                            'selector': selected, 'evaluation': evaluation})
    return {'format': 'cora-retrospective-baseline-results-v1',
            'scope': 'post-hoc comparisons on inspected scenes; no new confirmatory cohort',
            'source': {'merged_manifest_sha256': sha256(Path(merged_dir) / 'manifest.json'),
                       'merged_results_sha256': manifest['artifact_sha256']['results.json'],
                       'config_sha256': sha256(config_path), 'master_seed': master_seed,
                       'original_cora_recomputed': False, 'jaxnav_cached_rollouts': True,
                       'cora_scope': 'historical conditional suggestions, not authorized deployment',
                       'resource_scope': 'equal decision queries; original calibration and wall times not equalized',
                       'algorithm_configuration': {},
                       'source_code_sha256': {
                           str(p.relative_to(ROOT)): sha256(p) for p in (
                               ROOT / 'src/cora/benchmarks/organization_rl.py',
                               ROOT / 'src/cora/benchmarks/conservative_linear.py',
                               ROOT / 'src/cora/reconfiguration/retrospective_baselines.py',
                               Path(__file__).resolve(),
                           )}},
            'records': records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--merged-dir', type=Path, default=DEFAULT_MERGED)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise ValueError('Refusing to overwrite an existing output')
    merged = args.merged_dir.resolve()
    manifest = json.loads((merged / 'manifest.json').read_text())
    protected = [merged] + [Path(item['path']).resolve() for item in manifest['shards']]
    output = args.output.resolve()
    if any(output.is_relative_to(path) for path in protected):
        raise ValueError('Output cannot be placed in archived input directories')
    data = replay(merged, args.config, master_seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidental replacement of evidence.
    with args.output.open('x') as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write('\n')
    failures = sum(row['selector']['status'] != 'ok' for row in data['records'])
    print(json.dumps({'records': len(data['records']), 'failures': failures, 'output': str(args.output)}))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

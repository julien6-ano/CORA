#!/usr/bin/env python3
"""Run new selectors on one archived BRASIER territory with fresh episodes.

This produces a new post-hoc artifact. It does not rerun or overwrite CORA,
use the reference bank for queries, or make an end-to-end resource comparison.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

from cora.benchmarks.conservative_linear import run_conservative_linear
from cora.benchmarks.organization_rl import run_organization_rl
from cora.reconfiguration.retrospective_baselines import (
    budget_from_scene, evaluate_selection, fresh_brasier_observer, run_selector,
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_archived_unit(scene_path, merged_dir):
    """Verify merged and source shard fingerprints and bind the frozen choice."""
    scene_path = Path(scene_path).resolve(strict=True)
    merged_dir = Path(merged_dir).resolve(strict=True)
    if scene_path.name != 'scene.json' or not scene_path.is_file():
        raise ValueError('Expected an archived scene.json')
    scene = json.loads(scene_path.read_text())
    if scene.get('format') != 'cora-prospective-scene-v1' or scene.get('domain') != 'brasier':
        raise ValueError('Expected a prospective BRASIER scene')
    if scene_path.parents[3].name != 'brasier':
        raise ValueError('Unexpected shard scene layout')
    root = scene_path.parents[4]
    shard_manifest_path = root / 'manifest.json'
    shard = json.loads(shard_manifest_path.read_text())
    merged_path = merged_dir / 'manifest.json'
    merged = json.loads(merged_path.read_text())
    if shard.get('status') != 'complete' or merged.get('status') != 'complete':
        raise ValueError('Archived shard and merged cohort must be complete')
    if merged.get('format') != 'cora-prospective-merged-v1':
        raise ValueError('Expected a merged prospective cohort')
    if shard.get('config_sha256') != merged.get('config_sha256'):
        raise ValueError('Shard protocol differs from merged cohort')
    matches = [row for row in merged['shards'] if Path(row['path']).resolve() == root]
    if len(matches) != 1 or matches[0]['manifest_sha256'] != sha256(shard_manifest_path):
        raise ValueError('Shard manifest is not the one sealed in the merged cohort')
    relative = scene_path.relative_to(root).as_posix()
    if shard['artifacts_sha256'].get(relative) != sha256(scene_path):
        raise ValueError('Archived scene hash does not match the shard')
    bank_path = scene_path.with_name('raw_banks.npz')
    bank_relative = bank_path.relative_to(root).as_posix()
    if (shard['artifacts_sha256'].get(bank_relative) != sha256(bank_path)
            or scene['metadata'].get('raw_banks_sha256') != sha256(bank_path)):
        raise ValueError('Archived banks do not match the scene and shard hashes')
    results_path = merged_dir / 'results.json'
    if merged['artifact_sha256'].get('results.json') != sha256(results_path):
        raise ValueError('Merged CORA decisions do not match the manifest')
    identity = (scene['domain'], scene['context'], scene['scene_seed'], scene['metadata']['access'])
    if identity[1] not in ('forecast_day', 'open_season') or identity[3] not in ('full', 'restricted'):
        raise ValueError('Unknown context or access regime')
    if str(identity[2]) != scene_path.parents[1].name or identity[1] != scene_path.parents[2].name or identity[3] != scene_path.parent.name:
        raise ValueError('Scene metadata does not match its archived path')
    matches = []
    for row in json.loads(results_path.read_text()):
        result = row['evaluation']
        if (result.get('domain'), result.get('context'), result.get('scene_seed'), result.get('access')) == identity:
            matches.append(row)
    if len(matches) != 1:
        raise ValueError('Expected exactly one frozen CORA decision for this scene')
    original = matches[0]
    cora_selected = original['selection']['methods']['cora']
    # Compare evaluator output against the archived C3 result downstream, never
    # use the archived evaluation output as observation data for a selector.
    return scene, cora_selected, {
        'scene_path': str(scene_path), 'scene_sha256': sha256(scene_path),
        'raw_banks_sha256': sha256(bank_path), 'source_manifest_sha256': sha256(shard_manifest_path),
        'merged_manifest_sha256': sha256(merged_path), 'merged_results_sha256': sha256(results_path),
        'config_sha256': merged['config_sha256'],
    }


def run_unit(scene_path, merged_dir, *, run_seed, budget=None, methods=None,
             observer_factory=fresh_brasier_observer):
    """Run fixed method configurations on one source scene, using fresh keys."""
    scene, cora_selected, provenance = load_archived_unit(scene_path, merged_dir)
    original_budget = budget_from_scene(scene)
    if budget is None:
        budget = original_budget
    if type(budget) is not int or not 1 <= budget <= original_budget:
        raise ValueError('The pilot budget must fit within the archived CORA budget')
    available = {
        'q_learning': partial(run_organization_rl, 'q_learning'),
        'ppo': partial(run_organization_rl, 'ppo'),
        'conservative_linear': run_conservative_linear,
    }
    if methods is None:
        methods = tuple(available)
    if not methods or len(set(methods)) != len(methods) or not set(methods) <= set(available):
        raise ValueError('Methods must be a nonempty distinct subset of supported baselines')
    if type(run_seed) is not int or run_seed < 0:
        raise ValueError('An explicit nonnegative run seed is required')
    # Factory has no access to the frozen decision. Same keys across methods
    # give common random numbers; each query remains a newly simulated episode.
    observer = observer_factory(scene, run_seed, budget)
    records = []
    for name in methods:
        outcome = run_selector(scene, available[name], observer, seed=run_seed, config={}, budget=budget)
        scored = evaluate_selection(scene, outcome['selected_index'], cora_selected)
        records.append({'method': name, **outcome, 'evaluation': scored})
    return {
        'format': 'cora-retrospective-brasier-unit-v1',
        'scope': 'post-hoc comparison on archived territory; fresh method episodes; H3 assumed in archived CORA',
        'domain': 'brasier', 'context': scene['context'], 'access': scene['metadata']['access'],
        'scene_seed': scene['scene_seed'], 'original_cora_selected_index': cora_selected,
        'original_decision_budget': original_budget, 'new_decision_budget': budget,
        'equal_decision_budget': budget == original_budget, 'run_seed': run_seed,
        'episode_keys': 'sha256 domain-separated by context, territory, run seed and global query step',
        'provenance': provenance, 'records': records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--merged-dir', type=Path, required=True)
    parser.add_argument('--run-seed', type=int, required=True)
    parser.add_argument('--budget', type=int, help='Pilot only: lower than the original 704-episode budget')
    parser.add_argument('--methods', nargs='+', choices=('q_learning', 'ppo', 'conservative_linear'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Refusing to overwrite an existing output')
    merged = args.merged_dir.resolve(strict=True)
    manifest = json.loads((merged / 'manifest.json').read_text())
    protected = [merged] + [Path(item['path']).resolve() for item in manifest['shards']]
    if any(args.output.resolve().is_relative_to(path) for path in protected):
        raise ValueError('Output cannot be placed in archived input directories')
    result = run_unit(args.scene, args.merged_dir, run_seed=args.run_seed,
                      budget=args.budget, methods=args.methods)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'output': str(args.output), 'scene_seed': result['scene_seed'],
                      'budget': result['new_decision_budget'],
                      'methods': {row['method']: row['status'] for row in result['records']}}))
    if any(row['status'] != 'ok' for row in result['records']):
        raise SystemExit(1)


if __name__ == '__main__':
    main()

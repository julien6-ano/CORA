#!/usr/bin/env python3
"""Run one prepartitioned retrospective BRASIER shard from a verified capsule.

The capsule contains no reference returns. This worker neither connects to the
original computer nor evaluates the selections; evaluation occurs only after
repatriation against the independently archived reference bank.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time

METHODS = ('q_learning', 'ppo', 'conservative_linear')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_capsule(capsule_path, expected_sha, snapshot_archive, *, source_root=None):
    path = Path(capsule_path).resolve(strict=True)
    root = Path(source_root or Path(__file__).resolve().parents[1]).resolve(strict=True)
    if len(expected_sha) != 64 or digest(path) != expected_sha:
        raise ValueError('Capsule SHA-256 mismatch')
    capsule = json.loads(path.read_text())
    if capsule.get('format') != 'cora-retrospective-brasier-capsule-v1':
        raise ValueError('Unknown capsule format')
    if digest(snapshot_archive) != capsule.get('snapshot_sha256'):
        raise ValueError('Transferred source snapshot SHA-256 mismatch')
    files = capsule.get('snapshot_files_sha256')
    if not isinstance(files, dict) or not files:
        raise ValueError('Missing source file fingerprints')
    for relative, expected in files.items():
        rel = Path(relative)
        if rel.is_absolute() or '..' in rel.parts or not rel.parts:
            raise ValueError('Unsafe source path in capsule')
        candidate = root / rel
        if candidate.is_symlink() or not candidate.resolve(strict=True).is_relative_to(root):
            raise ValueError('Snapshot source path escapes its root')
        if digest(candidate) != expected:
            raise ValueError(f'Snapshot source hash differs: {relative}')
    # Reject injected source files that could shadow a verified Python module.
    for rel in ('src/cora', 'third_party/JaxMARL/jaxmarl', 'third_party/brasier'):
        folder = root / rel
        for candidate in folder.rglob('*'):
            if any(part in ('__pycache__', '.git', '.pytest_cache') for part in candidate.parts):
                continue
            if candidate.is_symlink():
                raise ValueError('Snapshot contains an unexpected symlink')
            if candidate.is_file() and not candidate.name.endswith(('.pyc', '.pyo')):
                if str(candidate.relative_to(root)) not in files:
                    raise ValueError(f'Unexpected file in snapshot: {candidate}')
    if files.get('inputs/archived_config.json') != capsule.get('config_sha256'):
        raise ValueError('Frozen configuration differs from capsule')
    if capsule.get('methods') != list(METHODS) or capsule.get('algorithm_configuration') != {}:
        raise ValueError('Unexpected selector configuration')
    count = capsule.get('shard_count')
    seed = capsule.get('run_seed')
    units = capsule.get('units')
    if type(count) is not int or count < 1 or type(seed) is not int or seed < 0 or not isinstance(units, list) or not units or count > len(units):
        raise ValueError('Invalid capsule partition')
    identities = []
    for unit in units:
        scene = unit['scene']
        if scene.get('domain') != 'brasier' or scene.get('format') != 'cora-prospective-scene-v1':
            raise ValueError('Invalid packed simulator scene')
        if any(key in scene for key in ('reference_means', 'means', 'radii')) or 'reference_radii' in scene.get('metadata', {}):
            raise ValueError('Capsule must not include decision or reference outcome banks')
        identity = (scene['context'], scene['scene_seed'], scene['metadata']['access'])
        if identity[0] not in ('forecast_day', 'open_season') or type(identity[1]) is not int or identity[2] not in ('full', 'restricted'):
            raise ValueError('Invalid packed scene identity')
        if unit['original_decision_budget'] != scene['metadata']['budget']:
            raise ValueError('Packed budget differs from frozen decision budget')
        if unit['original_cora_selected_index'] not in scene['targets']:
            raise ValueError('Frozen CORA choice is not a target')
        identities.append(identity)
    if len(set(identities)) != len(identities):
        raise ValueError('Capsule contains duplicate scenes')
    return capsule


def _exception_outcome(scene, budget, error):
    return {'status': 'failed', 'selected_index': int(scene['baseline']), 'budget': int(budget),
            'queries': [], 'exception_type': type(error).__name__, 'message': str(error),
            'wall_seconds': 0., 'cpu_seconds': 0., 'certificate': False, 'decision': None}


def run_packed_unit(unit, *, run_seed, observer_factory=None):
    """Run fixed selectors on one packed scene without any reference outcomes."""
    from functools import partial
    from cora.benchmarks.conservative_linear import run_conservative_linear
    from cora.benchmarks.organization_rl import run_organization_rl
    from cora.reconfiguration.retrospective_baselines import (
        budget_from_scene, fresh_brasier_keys, fresh_brasier_observer, run_selector,
    )
    scene = unit['scene']
    if any(key in scene for key in ('reference_means', 'means', 'radii')):
        raise ValueError('Packed unit contains outcome data')
    budget = budget_from_scene(scene)
    if budget != unit['original_decision_budget']:
        raise ValueError('Packed decision budget changed')
    fresh_brasier_keys(scene, run_seed, budget)
    methods = {'q_learning': partial(run_organization_rl, 'q_learning'),
               'ppo': partial(run_organization_rl, 'ppo'), 'conservative_linear': run_conservative_linear}
    factory = observer_factory or fresh_brasier_observer
    records = []
    try:
        observer = factory(scene, run_seed, budget)
    except Exception as error:
        records = [{'method': name, **_exception_outcome(scene, budget, error)} for name in METHODS]
    else:
        for name in METHODS:
            outcome = run_selector(scene, methods[name], observer, seed=run_seed, config={}, budget=budget)
            records.append({'method': name, **outcome})
    return {'format': 'cora-retrospective-brasier-unit-v1',
            'scope': 'post-hoc comparison on archived territory; fresh method episodes; H3 assumed in archived CORA',
            'domain': 'brasier', 'context': scene['context'], 'access': scene['metadata']['access'],
            'scene_seed': scene['scene_seed'], 'original_cora_selected_index': unit['original_cora_selected_index'],
            'original_decision_budget': budget, 'new_decision_budget': budget,
            'equal_decision_budget': True, 'run_seed': run_seed,
            'episode_keys': 'sha256 domain-separated by context, territory, run seed and global query step',
            'provenance': unit['provenance'], 'records': records}


def execute(capsule, capsule_sha, shard_index, output_root, *, unit_runner=run_packed_unit):
    count = capsule['shard_count']
    if type(shard_index) is not int or not 0 <= shard_index < count:
        raise ValueError('Shard index outside the capsule partition')
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    shard = output / f'shard-{shard_index:04d}'
    shard.mkdir(exist_ok=False)  # No silent retry after interruption.
    start = time.monotonic()
    summaries = []
    for unit in capsule['units'][shard_index::count]:
        scene = unit['scene']
        try:
            result = unit_runner(unit, run_seed=capsule['run_seed'])
        except Exception as error:
            records = [{'method': name, **_exception_outcome(scene, unit['original_decision_budget'], error)} for name in METHODS]
            result = {'format': 'cora-retrospective-brasier-unit-v1',
                      'scope': 'post-hoc comparison; failed unit uses status quo', 'domain': 'brasier',
                      'context': scene['context'], 'access': scene['metadata']['access'],
                      'scene_seed': scene['scene_seed'], 'original_cora_selected_index': unit['original_cora_selected_index'],
                      'original_decision_budget': unit['original_decision_budget'],
                      'new_decision_budget': unit['original_decision_budget'], 'equal_decision_budget': True,
                      'run_seed': capsule['run_seed'], 'provenance': unit['provenance'], 'records': records}
        name = f"{scene['context']}-{scene['scene_seed']}-{scene['metadata']['access']}.json"
        dest = shard / name
        tmp = shard / (name + '.writing')
        with tmp.open('x') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, dest)
        failures = [r['method'] for r in result['records'] if r['status'] != 'ok']
        summaries.append({'file': name, 'sha256': digest(dest), 'failed_methods': failures})
    control = {'format': 'cora-retrospective-brasier-shard-v1', 'capsule_sha256': capsule_sha,
               'snapshot_sha256': capsule['snapshot_sha256'], 'shard_index': shard_index,
               'shard_count': count, 'status': 'failed' if any(r['failed_methods'] for r in summaries) else 'complete',
               'elapsed_seconds': time.monotonic() - start, 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               'hostname': platform.node(), 'python': sys.version, 'platform': platform.platform(), 'units': summaries}
    with (shard / 'control.json').open('x') as stream:
        json.dump(control, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return control


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capsule', type=Path, required=True)
    parser.add_argument('--capsule-sha', required=True)
    parser.add_argument('--snapshot-archive', type=Path, required=True)
    parser.add_argument('--shard-index', type=int, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    capsule = verify_capsule(args.capsule, args.capsule_sha, args.snapshot_archive, source_root=root)
    output = args.output_root.resolve()
    if output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError('Shard output must not overlap the immutable source snapshot')
    sys.path.insert(0, str(root / 'src'))
    sys.path.insert(1, str(root / 'third_party/JaxMARL'))
    import cora
    if not Path(cora.__file__).resolve().is_relative_to((root / 'src').resolve()):
        raise ValueError('Imported CORA package does not match the snapshot')
    control = execute(capsule, args.capsule_sha, args.shard_index, args.output_root)
    print(json.dumps({'shard': args.shard_index, 'status': control['status'], 'units': len(control['units'])}))
    if control['status'] != 'complete':
        raise SystemExit(1)


if __name__ == '__main__':
    main()

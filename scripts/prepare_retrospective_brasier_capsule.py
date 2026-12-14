#!/usr/bin/env python3
"""Prepare a portable BRASIER retrospective capsule without submitting jobs.

Every frozen CORA choice and source scene is checked locally against the
archived manifest. Evaluation outcomes are removed before the capsule leaves
this machine. The generated snapshot still requires a compatible Python/JAX
runtime; it contains no environment, credentials, or scheduler submission.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('q_learning', 'ppo', 'conservative_linear')
PILOT_EPISODES = 32
PILOT_SECONDS = 11.833
PILOT_PEAK_MIB = 701


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def _index(value, count, label):
    if type(value) is not int or not 0 <= value < count:
        raise ValueError(f'Invalid {label}')
    return value


def _sanitized(scene):
    fields = ('format', 'domain', 'context', 'scene_seed', 'states', 'features',
              'baseline', 'accessible', 'targets', 'costs', 'experiments', 'seeds')
    metadata_fields = ('access', 'horizon', 'gamma', 'edit_cost_raw', 'budget',
                       'observation_counts', 'return_range')
    value = {key: scene[key] for key in fields}
    value['metadata'] = {key: scene['metadata'][key] for key in metadata_fields}
    return value


def _archived_units(merged_dir, config_path):
    merged_dir, config_path = Path(merged_dir).resolve(strict=True), Path(config_path).resolve(strict=True)
    merged_path, results_path = merged_dir / 'manifest.json', merged_dir / 'results.json'
    merged, cfg = read(merged_path), read(config_path)
    if merged.get('format') != 'cora-prospective-merged-v1' or merged.get('status') != 'complete':
        raise ValueError('A complete merged prospective manifest is required')
    if digest(config_path) != merged.get('config_sha256') or cfg != merged.get('config'):
        raise ValueError('Original frozen configuration differs from merged manifest')
    if digest(results_path) != merged.get('artifact_sha256', {}).get('results.json'):
        raise ValueError('Original merged results differ from the manifest')
    rows = read(results_path)
    if len(rows) != merged.get('results_count'):
        raise ValueError('Merged result count differs from manifest')
    expected = {(context, int(seed), access) for context in cfg['brasier']['contexts']
                for seed in cfg['scene_seeds'] for access in cfg['access']}
    frozen = {}
    for row in rows:
        ev = row['evaluation']
        if ev.get('domain') != 'brasier':
            continue
        key = (ev['context'], ev['scene_seed'], ev['access'])
        if key in frozen or key not in expected or type(ev['scene_seed']) is not int:
            raise ValueError('Duplicate or unexpected archived BRASIER result')
        selected = row['selection']['methods']['cora']
        if ev['methods']['cora'] != selected or ev['C3']['cora']['selected'] != selected:
            raise ValueError('Frozen CORA choices disagree within the archived result')
        frozen[key] = row
    if set(frozen) != expected or not expected:
        raise ValueError('Missing archived BRASIER decisions')
    units = {}
    seen_roots = set()
    for entry in merged['shards']:
        root = Path(entry['path']).resolve(strict=True)
        shard_path = root / 'manifest.json'
        if root in seen_roots or digest(shard_path) != entry['manifest_sha256']:
            raise ValueError('Original shard identity or manifest hash mismatch')
        seen_roots.add(root)
        shard = read(shard_path)
        if shard.get('status') != 'complete' or shard.get('config_sha256') != merged['config_sha256']:
            raise ValueError('Original shard status or configuration mismatch')
        for relative, expected_hash in shard['artifacts_sha256'].items():
            parts = Path(relative).parts
            if len(parts) != 5 or parts[0] != 'brasier' or parts[4] != 'scene.json':
                continue
            if Path(relative).is_absolute() or '..' in parts:
                raise ValueError('Unsafe source path in shard manifest')
            path = (root / relative).resolve(strict=True)
            if not path.is_relative_to(root) or digest(path) != expected_hash:
                raise ValueError('Original scene hash differs from shard manifest')
            scene = read(path)
            context, seed_text, access = parts[1:4]
            key = (context, int(seed_text), access)
            if key in units or key not in expected:
                raise ValueError('Duplicate or unexpected archived BRASIER scene')
            if (scene.get('format') != 'cora-prospective-scene-v1' or scene.get('domain') != 'brasier'
                    or (scene.get('context'), scene.get('scene_seed'), scene.get('metadata', {}).get('access')) != key):
                raise ValueError('Scene identity differs from archive path')
            bank = path.with_name('raw_banks.npz')
            bank_rel = str(bank.relative_to(root))
            if (digest(bank) != shard['artifacts_sha256'].get(bank_rel)
                    or digest(bank) != scene['metadata'].get('raw_banks_sha256')):
                raise ValueError('Original reference bank hash mismatch')
            result_path = path.with_name('result.json')
            result_rel = str(result_path.relative_to(root))
            if digest(result_path) != shard['artifacts_sha256'].get(result_rel) or read(result_path) != frozen[key]:
                raise ValueError('Per-scene CORA result differs from the merged record')
            metadata = scene['metadata']
            budget = metadata['budget']
            if (type(budget) is not int or budget != cfg['brasier']['experiment_count'] * cfg['brasier']['observation_repetitions']
                    or budget != frozen[key]['evaluation']['budget']
                    or len(metadata['observation_counts']) != len(scene['experiments'])
                    or sum(metadata['observation_counts']) != budget):
                raise ValueError('Scene decision budget differs from frozen CORA budget')
            selected = _index(frozen[key]['selection']['methods']['cora'], len(scene['states']), 'CORA choice')
            if selected not in scene['targets']:
                raise ValueError('CORA choice is not a deployment target')
            provenance = {'scene_path': str(path), 'scene_sha256': expected_hash,
                          'raw_banks_sha256': digest(bank), 'source_manifest_sha256': digest(shard_path),
                          'merged_manifest_sha256': digest(merged_path),
                          'merged_results_sha256': digest(results_path), 'config_sha256': merged['config_sha256']}
            units[key] = {'scene': _sanitized(scene), 'original_cora_selected_index': selected,
                          'original_decision_budget': budget, 'provenance': provenance}
    if set(units) != expected:
        raise ValueError('Missing sealed BRASIER scenes')
    return [units[key] for key in sorted(units)], merged, cfg


def _source_files(root, config_path):
    root = Path(root).resolve()
    files = {}
    for rel in ('src/cora', 'third_party/JaxMARL/jaxmarl', 'third_party/brasier'):
        for path in (root / rel).rglob('*'):
            if any(part in ('__pycache__', '.git', '.pytest_cache') for part in path.parts):
                continue
            if path.is_symlink():
                raise ValueError(f'Snapshot symlinks are not allowed: {path}')
            if path.is_file() and not path.name.endswith(('.pyc', '.pyo')):
                files[str(path.relative_to(root))] = path
    for rel in ('scripts/prepare_retrospective_brasier_capsule.py',
                'scripts/retrospective_brasier_capsule_worker.py', 'pyproject.toml', 'requirements-lock.txt'):
        path = root / rel
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Missing snapshot file: {rel}')
        files[rel] = path
    if not (root / 'third_party/brasier/CORA_PROVENANCE.json').is_file():
        raise ValueError('Missing BRASIER provenance')
    provenance = read(root / 'third_party/brasier/CORA_PROVENANCE.json')
    for rel, expected in provenance['files'].items():
        path = root / 'third_party/brasier' / rel
        if digest(path) != expected:
            raise ValueError(f'BRASIER source provenance mismatch: {rel}')
    files['inputs/archived_config.json'] = Path(config_path).resolve()
    return files


def _snapshot(path, files):
    hashes = {}
    with tarfile.open(path, 'w:gz') as archive:
        for name, source in sorted(files.items()):
            contents = source.read_bytes()
            hashes[name] = hashlib.sha256(contents).hexdigest()
            info = tarfile.TarInfo(name)
            info.size = len(contents)
            info.mode = 0o644
            info.mtime = 0
            archive.addfile(info, io.BytesIO(contents))
    with tarfile.open(path, 'r:gz') as archive:
        if set(archive.getnames()) != set(hashes):
            raise ValueError('Snapshot does not contain exactly the expected files')
        for name, expected in hashes.items():
            if hashlib.sha256(archive.extractfile(name).read()).hexdigest() != expected:
                raise ValueError(f'Snapshot verification failed: {name}')
    return hashes


def _commands(directory, capsule_sha, snapshot_sha, shards, walltime):
    # Instructions are reviewable examples only; preparation performs no SSH,
    # rsync, reservation, or scheduler submission.
    return f'''# Review the project-specific storage quota and cluster ledger before any transfer or reservation.
# Copy capsule.json and snapshot.tar.gz to a fresh persistent cluster directory by an approved method.
# On a compute node, in that directory, verify before extraction:
printf '%s  %s\\n' '{snapshot_sha}' snapshot.tar.gz | sha256sum -c -
printf '%s  %s\\n' '{capsule_sha}' capsule.json | sha256sum -c -
mkdir snapshot
tar -xzf snapshot.tar.gz -C snapshot
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1
export XLA_FLAGS='--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'
export PYTHONPATH="$PWD/snapshot/src:$PWD/snapshot/third_party/JaxMARL:$PWD/snapshot/third_party/brasier/src"
# Set PYTHON to the pinned Python 3.12 environment after checking versions on the allocated node.
# Run one command per shard, on an allocated compute node, with separate immutable output directories:
"$PYTHON" -u snapshot/scripts/retrospective_brasier_capsule_worker.py --capsule capsule.json --capsule-sha '{capsule_sha}' --snapshot-archive snapshot.tar.gz --shard-index SHARD_INDEX --output-root results
# SHARD_INDEX ranges from 0 to {shards - 1}; do not run on the front-end.
# Suggested planning request: 1 core, {walltime} per shard; this is a pilot extrapolation, not a reservation.
# Repatriate all shard outputs and failure logs; reconcile missing shards before any retry.
'''


def prepare(merged_dir, config_path, output_dir, *, shards=32, run_seed=20261212, source_root=ROOT):
    if type(shards) is not int or shards < 1 or type(run_seed) is not int or run_seed < 0:
        raise ValueError('Shards must be positive and the run seed nonnegative')
    units, merged, cfg = _archived_units(merged_dir, config_path)
    if shards > len(units):
        raise ValueError('Cannot use more shards than scenes')
    output = Path(output_dir).resolve()
    protected = [Path(merged_dir).resolve()] + [Path(item['path']).resolve() for item in merged['shards']]
    if any(output.is_relative_to(root) or root.is_relative_to(output) for root in protected):
        raise ValueError('Capsule output must not overlap archived inputs')
    files = _source_files(source_root, config_path)
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / 'snapshot.tar.gz'
    hashes = _snapshot(snapshot, files)
    per_unit = PILOT_SECONDS * (units[0]['original_decision_budget'] / PILOT_EPISODES) * len(METHODS)
    max_units = math.ceil(len(units) / shards)
    projected_seconds = 1.5 * per_unit * max_units + 300
    wall_hours = math.ceil(projected_seconds / 3600)
    capsule = {'format': 'cora-retrospective-brasier-capsule-v1',
               'scope': 'post-hoc comparison; original CORA selections frozen; reference observations excluded',
               'snapshot_sha256': digest(snapshot), 'snapshot_files_sha256': hashes,
               'merged_manifest_sha256': digest(Path(merged_dir) / 'manifest.json'),
               'merged_results_sha256': digest(Path(merged_dir) / 'results.json'),
               'config_sha256': merged['config_sha256'], 'shard_count': shards,
               'run_seed': run_seed, 'methods': list(METHODS), 'algorithm_configuration': {},
               'planning_estimate': {'basis': 'one 32-episode local pilot; initialization included; extrapolation only',
                    'pilot_episodes_one_method': PILOT_EPISODES, 'pilot_elapsed_seconds': PILOT_SECONDS,
                    'pilot_peak_rss_mib': PILOT_PEAK_MIB, 'unit_count': len(units),
                    'method_count': len(METHODS), 'max_units_per_shard': max_units,
                    'safety_factor': 1.5, 'additional_seconds_per_shard': 300,
                    'estimated_seconds_per_unit_with_all_methods_before_margin': per_unit,
                    'estimated_seconds_per_shard_with_margin': projected_seconds,
                    'suggested_walltime_hours': wall_hours, 'suggested_cores_per_shard': 1,
                    'approx_total_reserved_core_hours': shards * wall_hours,
                    'memory_mib_per_worker_with_50pct_margin': 1.5 * PILOT_PEAK_MIB,
                    'limitations': 'not a speed measurement across all methods, hardware, scenes or load; queue, transfer and setup excluded'},
               'units': units}
    capsule_path = output / 'capsule.json'
    capsule_path.write_text(json.dumps(capsule, indent=2, allow_nan=False) + '\n')
    capsule_sha = digest(capsule_path)
    (output / 'commands.txt').write_text(_commands(output, capsule_sha, capsule['snapshot_sha256'], shards,
                                                   f'{wall_hours:02d}:00:00'))
    return {'capsule': str(capsule_path), 'capsule_sha256': capsule_sha,
            'snapshot': str(snapshot), 'snapshot_sha256': capsule['snapshot_sha256'],
            'commands': str(output / 'commands.txt'), 'planning_estimate': capsule['planning_estimate']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--merged-dir', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--shards', type=int, default=32)
    parser.add_argument('--run-seed', type=int, default=20261212)
    args = parser.parse_args(argv)
    print(json.dumps(prepare(args.merged_dir, args.config, args.output_dir,
                             shards=args.shards, run_seed=args.run_seed), indent=2))


if __name__ == '__main__':
    main()

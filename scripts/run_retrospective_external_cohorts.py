#!/usr/bin/env python3
"""Plan or run the two historical external-cohort replays locally.

Default is read-only dry-run. --confirm executes commands sequentially, with
separate logs and durable action events. An interrupted or failed action is
never silently retried; inspect it and choose a new output directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

try:
    from scripts.run_retrospective_jaxnav_external import load_archive
    from scripts.run_retrospective_brasier_external import load_cohort, _unit_inputs
except ModuleNotFoundError as error:
    if error.name != 'scripts':
        raise
    from run_retrospective_jaxnav_external import load_archive
    from run_retrospective_brasier_external import load_cohort, _unit_inputs

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / '.venv/bin/python'
JAX_DRIVER = ROOT / 'scripts/run_retrospective_jaxnav_external.py'
BRASIER_DRIVER = ROOT / 'scripts/run_retrospective_brasier_external.py'
ANALYSIS_DRIVER = ROOT / 'scripts/analyze_retrospective_external.py'
JAX_CAMPAIGN = ROOT / 'outputs/external-baseline-jaxnav-v2-20261205'
BRASIER_PROTOCOL = ROOT / 'configs/brasier_external_cohort_v1_seal.json'
BRASIER_RECOVERY = ROOT / 'outputs/brasier-external-reconstructed-20261205'
BRASIER_ORIGINAL = ROOT / 'outputs/brasier-external-recovery-orchestrator-20261205/analysis-primary/results.json'
SOURCE_FILES = (Path(__file__).resolve(), JAX_DRIVER, BRASIER_DRIVER, ANALYSIS_DRIVER,
                ROOT / 'src/cora/reconfiguration/retrospective_baselines.py',
                ROOT / 'src/cora/reconfiguration/prospective_jaxnav.py',
                ROOT / 'src/cora/reconfiguration/confirmatory_analysis.py',
                ROOT / 'src/cora/benchmarks/organization_rl.py',
                ROOT / 'src/cora/benchmarks/conservative_linear.py')
METHODS = ('q_learning', 'ppo', 'conservative_linear')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def prepare(workspace=ROOT, *, master_seed=20261212):
    """Validate frozen sources and archive identities without writing anything."""
    if type(master_seed) is not int or master_seed < 0:
        raise ValueError('A nonnegative integer master seed is required')
    if not PYTHON.is_file():
        raise ValueError('The project virtual environment is missing')
    state, seal, audit, views = load_archive(JAX_CAMPAIGN, workspace)
    seeds = seal['assessment_seeds']
    if len(seeds) != 200 or len(set(seeds)) != 200:
        raise ValueError('Expected the original 200-scene JaxNav cohort')
    if len(views) != 1200:
        raise ValueError('Expected two contexts and three budget views per JaxNav scene')
    cohort = load_cohort(BRASIER_PROTOCOL, BRASIER_RECOVERY, BRASIER_ORIGINAL)
    units = []
    for context, seed in cohort['identities']:
        _, cora, bank_path, manifest_path = _unit_inputs(cohort, context, seed)
        units.append({'context': context, 'seed': seed, 'cora_selected': cora,
                      'bank_sha256': sha256(bank_path), 'manifest_sha256': sha256(manifest_path)})
    if len(units) != 80:
        raise ValueError('Expected the original 80-territory BRASIER cohort')
    # The per-scene loaders already verified the historical result hashes; keep
    # their identities so a resumed launcher cannot silently change inputs.
    jax_units = {}
    for (_, seed, _, _), view in views.items():
        unit = view['unit']
        identity = {'source_sha256': unit['sha256'], 'manifest_sha256': unit['unit_manifest_sha256'],
                    'status_sha256': unit['unit_status_sha256']}
        if seed in jax_units and jax_units[seed] != identity:
            raise ValueError('A JaxNav unit has inconsistent historical source metadata')
        jax_units[seed] = identity
    return {'format': 'cora-retrospective-external-local-launch-v1', 'master_seed': master_seed,
            'workspace': str(Path(workspace).resolve()), 'jaxnav_campaign': str(JAX_CAMPAIGN),
            'jaxnav_seal_sha256': state['seal_sha256'], 'jaxnav_analysis_sha256': audit['analysis_sha256'],
            'jaxnav_state_sha256': sha256(JAX_CAMPAIGN / 'state.json'),
            'jaxnav_seeds': seeds, 'jaxnav_sources': {str(k): v for k, v in sorted(jax_units.items())},
            'brasier_protocol_sha256': cohort['protocol_sha256'],
            'brasier_recovery_sha256': cohort['recovery_sha256'],
            'brasier_original_results_sha256': cohort['original_results_sha256'],
            'brasier_units': units, 'methods': list(METHODS),
            'source_sha256': {str(path.relative_to(ROOT)): sha256(path) for path in SOURCE_FILES},
            'scope': 'post-hoc historical comparisons; CORA preparation costs are not equalized',
            'brasier_caveat': 'Original worker manifests failed; metadata and keys were reconstructed after failure.'}


def _output_is_safe(output):
    output = Path(output).resolve()
    protected = (JAX_CAMPAIGN.resolve(), BRASIER_RECOVERY.resolve(), BRASIER_ORIGINAL.parent.resolve())
    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in protected):
        raise ValueError('Output must not contain or be inside any historical evidence directory')
    if output == ROOT or ROOT.is_relative_to(output):
        raise ValueError('Output cannot be the workspace or one of its parents')
    return output


def _append(path, event):
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def _events(path):
    if not path.exists():
        return []
    result = []
    for line in path.read_text().splitlines():
        event = json.loads(line)
        if not isinstance(event, dict) or event.get('event') not in ('started', 'finished'):
            raise ValueError('Invalid launcher action journal')
        result.append(event)
    started = {e['id'] for e in result if e['event'] == 'started'}
    finished = {e['id'] for e in result if e['event'] == 'finished'}
    if len(started) != sum(e['event'] == 'started' for e in result) or len(finished) != sum(e['event'] == 'finished' for e in result):
        raise ValueError('Duplicate launcher action identifiers')
    if started != finished or any(e.get('returncode') != 0 for e in result if e['event'] == 'finished'):
        raise ValueError('A prior action is unfinished or failed; no automatic retry')
    return result


def _run_action(output, events_path, *, label, command, timeout, env, run=subprocess.run):
    """Run sequentially with exclusive logs; only explicit timeout may kill."""
    existing = _events(events_path)
    number = 1 + sum(item['event'] == 'started' for item in existing)
    action_id = f'{number:04d}-{label}'
    stdout_path = output / 'logs' / f'{action_id}.stdout.log'
    stderr_path = output / 'logs' / f'{action_id}.stderr.log'
    # Create logs before the action marker; both creations are exclusive.
    with stdout_path.open('x', encoding='utf-8') as stdout, stderr_path.open('x', encoding='utf-8') as stderr:
        _append(events_path, {'event': 'started', 'id': action_id, 'label': label,
                              'command': list(map(str, command)), 'started_unix': time.time(),
                              'stdout': str(stdout_path), 'stderr': str(stderr_path),
                              'explicit_hard_timeout_seconds': timeout})
        try:
            result = run(list(map(str, command)), cwd=ROOT, env=env, stdout=stdout, stderr=stderr,
                         timeout=timeout, check=False)
        except subprocess.TimeoutExpired as error:
            _append(events_path, {'event': 'finished', 'id': action_id, 'returncode': -1,
                                  'status': 'explicit_hard_timeout', 'message': str(error),
                                  'finished_unix': time.time()})
            raise RuntimeError(f'{label} exceeded the explicitly set hard timeout') from error
        except BaseException:
            # Absence of a finish record forces reconciliation after an
            # interruption; do not assume the child stopped or completed.
            raise
        _append(events_path, {'event': 'finished', 'id': action_id, 'returncode': result.returncode,
                              'status': 'complete' if result.returncode == 0 else 'failed',
                              'finished_unix': time.time()})
    if result.returncode != 0:
        raise RuntimeError(f'{label} failed; see {stderr_path}')


def _existing_success(events_path, label):
    events = _events(events_path)
    by_id = {event['id']: event for event in events if event['event'] == 'finished'}
    return any(event['label'] == label and by_id[event['id']]['returncode'] == 0
               for event in events if event['event'] == 'started')


def _check_merged(path, units, seeds):
    """Check the merged file against already independently verified units."""
    state_path = path.with_name(path.name + '.state.json')
    if not path.is_file() or path.is_symlink() or not state_path.is_file() or state_path.is_symlink():
        raise ValueError('Merged JaxNav output is incomplete or ambiguous')
    state = json.loads(state_path.read_text())
    data = json.loads(path.read_text())
    if (state.get('status') != 'complete' or state.get('output_sha256') != sha256(path)
        or data.get('format') != 'cora-retrospective-external-jaxnav-results-v1'):
        raise ValueError('Merged JaxNav output is failed or altered')
    rows = data.get('source', {}).get('merged_units', [])
    by_seed = {row['scene_seed']: row for row in rows}
    if len(by_seed) != len(rows) or set(by_seed) != set(seeds):
        raise ValueError('Merged JaxNav does not contain the sealed scene family')
    for seed in seeds:
        unit = units / f'{seed}.json'
        state_file = unit.with_name(unit.name + '.state.json')
        if (by_seed[seed]['output_sha256'] != sha256(unit)
            or by_seed[seed]['state_sha256'] != sha256(state_file)):
            raise ValueError('Merged JaxNav unit hashes have changed')


def _check_brasier(directory, spec):
    path = directory / 'manifest.json'
    if not path.is_file() or path.is_symlink():
        raise ValueError('BRASIER output is incomplete or ambiguous')
    manifest = json.loads(path.read_text())
    if (manifest.get('format') != 'cora-retrospective-brasier-external-campaign-v1'
        or manifest.get('protocol_sha256') != spec['brasier_protocol_sha256']
        or manifest.get('original_results_sha256') != spec['brasier_original_results_sha256']
        or manifest.get('recovery_sha256') != spec['brasier_recovery_sha256']
        or manifest.get('run_seed') != spec['master_seed'] or tuple(manifest.get('methods', ())) != METHODS):
        raise ValueError('BRASIER manifest differs from the frozen source or settings')
    expected = {(u['context'], u['seed']) for u in spec['brasier_units']}
    rows = manifest.get('results', [])
    if (manifest.get('planned') != len(expected) or len(rows) != len(expected)
        or {(r['context'], r['seed']) for r in rows} != expected):
        raise ValueError('BRASIER manifest has missing or duplicate territory units')
    for row in rows:
        path = Path(row.get('path', '')).resolve()
        if (row.get('status') != 'ok' or not path.is_relative_to(directory.resolve() / 'units')
            or not path.is_file() or path.is_symlink() or sha256(path) != row.get('sha256')):
            raise ValueError('A BRASIER territory is failed, missing or altered')
    return sha256(directory / 'manifest.json')


def execute(output, spec, *, hard_timeout=None, run=subprocess.run):
    output = _output_is_safe(output)
    if hard_timeout is not None and (not isinstance(hard_timeout, (float, int)) or hard_timeout <= 0):
        raise ValueError('Hard timeout must be positive when explicitly requested')
    output.mkdir(parents=True, exist_ok=True)
    settings = output / 'settings.json'
    if settings.exists():
        if settings.is_symlink() or json.loads(settings.read_text()) != spec:
            raise ValueError('Existing launcher settings or sources have changed')
    else:
        if any(output.iterdir()):
            raise ValueError('Refusing to adopt a nonempty directory not created by this launcher')
        with settings.open('x', encoding='utf-8') as stream:
            json.dump(spec, stream, indent=2, allow_nan=False)
            stream.write('\n')
    logs = output / 'logs'
    logs.mkdir(exist_ok=True)
    units = output / 'jaxnav-units'
    units.mkdir(exist_ok=True)
    events_path = output / 'actions.jsonl'
    _events(events_path)
    lock = output / 'launcher.lock'
    try:
        with lock.open('x', encoding='utf-8') as stream:
            stream.write(f'{os.getpid()}\n')
    except FileExistsError as error:
        raise ValueError('Launcher lock exists; inspect and reconcile the earlier run manually') from error
    env = os.environ.copy()
    env.update({'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                'JAX_PLATFORM_NAME': 'cpu'})
    base_jax = [PYTHON, JAX_DRIVER, '--campaign', JAX_CAMPAIGN, '--workspace', ROOT,
                '--seed', str(spec['master_seed'])]
    try:
        for seed in spec['jaxnav_seeds']:
            path = units / f'{seed}.json'
            state = path.with_name(path.name + '.state.json')
            partial = path.with_name(path.name + '.partial')
            exists = [x.exists() or x.is_symlink() for x in (path, state, partial)]
            cmd = base_jax + ['--scene-seed', str(seed), '--output', path]
            if any(exists):
                if exists != [True, True, False]:
                    raise ValueError(f'JaxNav unit {seed} is incomplete or ambiguous; no automatic retry')
                _run_action(output, events_path, label=f'jaxnav-verify-{seed}',
                            command=cmd + ['--verify-existing'], timeout=hard_timeout, env=env, run=run)
            else:
                _run_action(output, events_path, label=f'jaxnav-run-{seed}', command=cmd,
                            timeout=hard_timeout, env=env, run=run)
        merged = output / 'jaxnav-merged.json'
        merged_state = merged.with_name(merged.name + '.state.json')
        if merged.exists() or merged_state.exists():
            if not _existing_success(events_path, 'jaxnav-merge'):
                raise ValueError('Existing merged output has no successful launcher action')
            _check_merged(merged, units, spec['jaxnav_seeds'])
        else:
            _run_action(output, events_path, label='jaxnav-merge',
                command=base_jax + ['--merge-units-dir', units, '--output', merged],
                timeout=hard_timeout, env=env, run=run)
            _check_merged(merged, units, spec['jaxnav_seeds'])
        brasier = output / 'brasier-external'
        if brasier.exists():
            if not _existing_success(events_path, 'brasier-run'):
                raise ValueError('Existing BRASIER output is unfinished or ambiguous; no automatic retry')
            _check_brasier(brasier, spec)
        else:
            _run_action(output, events_path, label='brasier-run',
                command=[PYTHON, BRASIER_DRIVER, '--protocol', BRASIER_PROTOCOL,
                         '--reconstructed-root', BRASIER_RECOVERY, '--original-results', BRASIER_ORIGINAL,
                         '--output', brasier, '--run-seed', str(spec['master_seed'])],
                timeout=hard_timeout, env=env, run=run)
            _check_brasier(brasier, spec)
        analysis = output / 'external-analysis.json'
        if analysis.exists():
            raise ValueError('Analysis output already exists; preserve it and inspect before a new analysis')
        _run_action(output, events_path, label='external-analysis',
            command=[PYTHON, ANALYSIS_DRIVER, '--jaxnav-results', merged, '--jaxnav-campaign', JAX_CAMPAIGN,
                     '--brasier-directory', brasier, '--protocol', BRASIER_PROTOCOL, '--recovery-root', BRASIER_RECOVERY,
                     '--original-results', BRASIER_ORIGINAL, '--output', analysis],
            timeout=hard_timeout, env=env, run=run)
        if not analysis.is_file() or analysis.is_symlink():
            raise ValueError('Analysis completed without a regular output file')
        return {'status': 'complete', 'analysis': str(analysis), 'analysis_sha256': sha256(analysis)}
    finally:
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New launcher-owned output directory')
    parser.add_argument('--seed', type=int, default=20261212)
    parser.add_argument('--hard-timeout-seconds', type=float, help='Optional explicit hard timeout per subprocess')
    parser.add_argument('--confirm', action='store_true', help='Execute local replays; default is read-only dry-run')
    args = parser.parse_args()
    output = _output_is_safe(args.output)
    spec = prepare(master_seed=args.seed)
    if not args.confirm:
        print(json.dumps({'mode': 'dry-run; no files written', 'output': str(output),
                          'jaxnav_scenes': len(spec['jaxnav_seeds']), 'brasier_territories': len(spec['brasier_units']),
                          'methods': spec['methods'], 'source_sha256': spec['source_sha256'],
                          'steps': ['replay or independently verify each JaxNav unit', 'verify and merge JaxNav units',
                                    'replay 80 BRASIER territories', 'run combined post-hoc analysis'],
                          'time_estimate': 'not established; one-territory BRASIER smoke is not a full-cohort estimate',
                          'caveat': spec['brasier_caveat']}, indent=2))
        return
    print(json.dumps(execute(output, spec, hard_timeout=args.hard_timeout_seconds)))


if __name__ == '__main__':
    main()

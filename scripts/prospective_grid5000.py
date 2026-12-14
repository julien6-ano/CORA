"""One-shot prospective transport; no automatic resubmission.

Nancy's persistent home holds the snapshot and outputs. The pre-existing
Rennes allocation ledger remains authoritative across sites. Interrupted and
ambiguous submissions retain their reserved budget for manual reconciliation.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
NANCY = 'jsoule@nancy.grid5000.fr'
RENNES = 'jsoule@rennes.grid5000.fr'
ENV = '/home/jsoule/cora-grid5000/releases/g5k-pilot-20261014-v3-2a1532a4ff83'
LEDGER = '/home/jsoule/cora-grid5000/constrained-allocation-ledger.json'
LEDGER_SOURCE = '/home/jsoule/cora-grid5000/characterization/icaps-characterization-v3-pilot-20261128/release/CORA/src'
BASE = '/home/jsoule/cora-prospective-grid5000'
ITEMS = ['src/cora', 'third_party/JaxMARL/jaxmarl', 'third_party/brasier',
         'scripts/generate_icaps_conditioned_values.py', 'scripts/run_prospective_campaign.py',
         'scripts/merge_prospective_campaign.py', 'scripts/freeze_prospective_final.py',
         'scripts/check_prospective_node.py',
         'scripts/prospective_grid5000_job.sh', 'configs/prospective_pilot_v1.json',
         'pyproject.toml', 'requirements-lock.txt']


def command(args, *, check=True):
    return subprocess.run(args, text=True, capture_output=True, check=check)


def ssh(host, remote, check=True):
    return command(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-J', 'g5k', host, remote], check=check)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local_run_folder(run_id):
    """Place new mutable run records under experiments, never old evidence."""
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{3,79}', run_id):
        raise ValueError('Invalid run identifier')
    workspace = ROOT.resolve()
    experiments = ROOT / 'experiments'
    runs = experiments / 'prospective_grid5000'
    if experiments.is_symlink() or runs.is_symlink():
        raise ValueError('Experiments and run directories cannot be symlinks')
    allowed = experiments.resolve()
    forbidden = ('outputs', 'imports', 'src', 'scripts', 'paper', 'third_party', 'tests', 'configs')
    if (allowed == workspace or not allowed.is_relative_to(workspace)
            or any(allowed.is_relative_to((ROOT / name).resolve()) for name in forbidden)):
        raise ValueError('Experiments directory must not alias protected evidence or source trees')
    candidate = allowed / 'prospective_grid5000' / run_id
    if candidate.is_symlink():
        raise ValueError('Run directory cannot be a symlink')
    folder = candidate.resolve()
    if not folder.is_relative_to(allowed):
        raise ValueError('Run directory escapes experiments through a symlink')
    return folder


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def _check_status_paths(folder, retrieve):
    """Reject pre-existing links before status writes or an rsync retrieval.

    The check is not an immutable filesystem sandbox: concurrent replacement
    after this check remains possible and must be prevented externally.
    """
    for name in ('state.json', 'oar-status.json', 'ledger-settlement.json',
                 'retrieval-verification.json'):
        path = folder / name
        if path.is_symlink():
            raise ValueError(f'Status file cannot be a symlink: {name}')
        if path.is_file() and path.stat().st_nlink != 1:
            raise ValueError(f'Status file cannot be a hard link: {name}')
    if retrieve:
        remote = folder / 'remote'
        if remote.is_symlink() or (remote.exists() and not remote.is_dir()):
            raise ValueError('Retrieval directory must be a real directory')
        if remote.exists():
            for path in remote.rglob('*'):
                if path.is_symlink():
                    raise ValueError('Retrieval tree cannot contain symlinks')
                # rsync -a can chmod or retime an unchanged destination file.
                # If that inode is shared with protected evidence, even a
                # metadata-only update would mutate the protected file.
                if path.is_file() and path.stat().st_nlink != 1:
                    raise ValueError('Retrieval tree cannot contain hard-linked files')


def _confirmed_oar_info(raw, state):
    """Require scheduler identity to match the run before settlement/retrieval."""
    if not isinstance(raw, dict):
        raise ValueError('Scheduler result must be a JSON object')
    info = raw.get(str(state['job_id']), raw)
    if (not isinstance(info, dict) or type(info.get('id')) is not int
            or info['id'] != state['job_id']
            or info.get('name') != state['allocation_id']
            or info.get('owner') != NANCY.split('@', 1)[0]):
        raise ValueError('Scheduler job identity does not match the recorded allocation')
    return info


def _single_submitted_job_id(returncode, stdout):
    """Reject every ambiguous scheduler acknowledgement; do not retry."""
    matches = re.findall(r'^OAR_JOB_ID=(\d+)\s*$', stdout, re.M)
    if returncode or len(matches) != 1 or int(matches[0]) < 1:
        raise RuntimeError('Submission ambiguous or failed; do not resubmit, reconcile by unique job name')
    return int(matches[0])


def quota(required_bytes=3 * 1024**3, required_inodes=10000):
    report = ssh(NANCY, 'quota -w -p && df -B1 "$HOME" && df -i "$HOME"', check=False)
    rows = []
    for line in report.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 9:
            try:
                rows.append([int(x.rstrip('*')) for x in parts[-8:]])
            except ValueError:
                pass
    if len(rows) != 1:
        raise RuntimeError('Cannot establish the Nancy personal quota and inode limits')
    used, soft, hard, grace, files, fsoft, fhard, fgrace = rows[0]
    if (soft and used > soft) or (fsoft and files > fsoft):
        raise RuntimeError('Nancy soft quota exceeded; no transfer or submission')
    if report.returncode != 0:
        raise RuntimeError('Nancy quota command failed; no transfer or submission')
    byte_limits = [1024 * (v-used) for v in (soft, hard) if v]
    inode_limits = [v-files for v in (fsoft, fhard) if v]
    if not byte_limits or not inode_limits or min(byte_limits) < required_bytes or min(inode_limits) < required_inodes:
        raise RuntimeError('Insufficient verified personal quota for this stage')
    return {'stdout': report.stdout, 'returncode': report.returncode,
            'available_bytes_personal': min(byte_limits), 'available_inodes_personal': min(inode_limits)}


def ledger_quota():
    """Read-only gate for the unique Rennes ledger before a Nancy transfer.

    Reserving uses an atomic replacement of the ledger, requiring additional
    blocks and an inode on Rennes. The check neither writes the ledger nor
    proves future availability: the quota can change immediately afterwards.
    """
    code = ('quota -w -p && '
            f'stat -c "CORA_LEDGER_BYTES %s" {shellquote(LEDGER)}; '
            f'test -r {shellquote(LEDGER)} && '
            f'test -w {shellquote(str(Path(LEDGER).parent))} && '
            f'test -r {shellquote(LEDGER_SOURCE + "/cora/constrained/budget.py")} && '
            f'test -r {shellquote(LEDGER_SOURCE + "/cora/server/storage.py")} && '
            'printf "CORA_LEDGER_CODE_READABLE\\n"')
    report = ssh(RENNES, code, check=False)
    rows, sizes = [], []
    for line in report.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == 'CORA_LEDGER_BYTES':
            try:
                sizes.append(int(parts[1]))
            except ValueError:
                pass
        if len(parts) >= 9:
            try:
                rows.append([int(x.rstrip('*')) for x in parts[-8:]])
            except ValueError:
                pass
    if len(rows) != 1 or len(sizes) != 1 or sizes[0] < 1 or 'CORA_LEDGER_CODE_READABLE' not in report.stdout:
        raise RuntimeError('Cannot establish the unique Rennes ledger, code and quota; no transfer')
    used, soft, hard, grace, files, fsoft, fhard, fgrace = rows[0]
    if (soft and used > soft) or (fsoft and files > fsoft):
        raise RuntimeError('Rennes ledger home soft quota exceeded; no transfer or submission')
    if report.returncode != 0:
        raise RuntimeError('Rennes ledger quota command failed; no transfer or submission')
    byte_limits = [1024 * (v-used) for v in (soft, hard) if v]
    inode_limits = [v-files for v in (fsoft, fhard) if v]
    required_bytes = max(1024**2, 2 * sizes[0])
    if not byte_limits or not inode_limits or min(byte_limits) < required_bytes or min(inode_limits) < 2:
        raise RuntimeError('Insufficient verified Rennes quota to update the ledger atomically')
    return {'available_bytes_personal': min(byte_limits), 'available_inodes_personal': min(inode_limits),
            'ledger_bytes': sizes[0], 'minimum_reserve_bytes': required_bytes,
            'scope': 'Read-only quota estimate, not a reservation or proof of future availability'}


def ledger(action, identity, *, elapsed=None, stage='pilot', seconds=3600):
    code = ('import json;from cora.constrained import budget;'
            + (f'v=budget.reserve({LEDGER!r},{identity!r},stage={stage!r},cores=8,seconds={int(seconds)},'
               f'metadata={{"site":"nancy","run_id":{identity!r}}});' if action == 'reserve' else
               f'v=budget.finish({LEDGER!r},{identity!r},elapsed_seconds={float(elapsed)!r});')
            + 'print(json.dumps(v))')
    return json.loads(ssh(RENNES, f'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH={LEDGER_SOURCE} python3 -c {shellquote(code)}').stdout)


def shellquote(value):
    import shlex
    return shlex.quote(value)


def remaining_final_budget():
    data = json.loads(ssh(RENNES, f'cat {LEDGER}').stdout)
    rows = list(data['allocations'].values())
    used = lambda selected: sum(x.get('actual_core_hours', x['reserved_core_hours']) for x in selected)
    return min(data['total_cap'] - used(rows),
               data['caps']['final'] - used(x for x in rows if x['stage'] == 'final'))


def verify_retrieved(folder, state):
    output = folder / 'remote/output'
    manifest_path = output / 'manifest.json'
    if not manifest_path.exists():
        return {'status': 'incomplete', 'reason': 'manifest missing; partial output retained'}
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('status') != 'complete':
        return {'status': 'incomplete', 'reason': manifest.get('error', manifest.get('status'))}
    artifacts = manifest.get('artifacts_sha256', {})
    for path, expected in artifacts.items():
        candidate = (output / path).resolve()
        if not candidate.is_relative_to(output.resolve()) or digest(candidate) != expected:
            raise ValueError(f'Artifact checksum mismatch after retrieval: {path}')
    with tarfile.open(folder / 'snapshot.tar.gz', 'r:gz') as tar:
        for path, expected in manifest['source_sha256'].items():
            if hashlib.sha256(tar.extractfile(path).read()).hexdigest() != expected:
                raise ValueError(f'Scientific source mismatch after retrieval: {path}')
        stage = state.get('stage', 'pilot')
        config_rel = f'inputs/{stage}_config.json'
        if config_rel not in tar.getnames() and stage == 'pilot':
            config_rel = 'configs/prospective_pilot_v1.json'
        if hashlib.sha256(tar.extractfile(config_rel).read()).hexdigest() != manifest['config_sha256']:
            raise ValueError('Retrieved manifest does not match archived configuration')
    results = json.loads((output / 'results.json').read_text())
    per_scene = list((output / 'jaxnav').rglob('result.json')) + list((output / 'brasier').rglob('result.json'))
    canonical = lambda obj: json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)
    if sorted(map(canonical, results)) != sorted(canonical(json.loads(p.read_text())) for p in per_scene):
        raise ValueError('Aggregate and individual results differ')
    raw_files = 0
    for scene in (output / 'brasier').rglob('scene.json'):
        data = json.loads(scene.read_text())
        if digest(scene.parent / 'raw_banks.npz') != data['metadata']['raw_banks_sha256']:
            raise ValueError(f'BRASIER raw-bank checksum mismatch: {scene}')
        raw_files += 1
    seals = 0
    for seal in (output / 'jaxnav_raw').rglob('COMPLETED.json'):
        for rel, expected in json.loads(seal.read_text()).get('files', {}).items():
            if digest(seal.parent / rel) != expected:
                raise ValueError(f'JaxNav record checksum mismatch: {seal.parent / rel}')
        seals += 1
    if not seals or not raw_files:
        raise ValueError('At least one JaxNav seal and BRASIER bank are required')
    return {'status': 'verified', 'artifact_count': len(artifacts), 'scientific_source_count': len(manifest['source_sha256']),
            'individual_result_count': len(per_scene), 'jaxnav_seal_count': seals,
            'brasier_raw_bank_count': raw_files, 'limitations': 'Integrity checks are not independent scientific replication.'}


@contextmanager
def _local_final_launch_lock(folder):
    """Serialize final launches sharing this workspace; not a distributed lock."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    path = folder.parent / '.final-controller.lock'
    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW
    fd = os.open(path, flags, 0o600)
    try:
        if os.fstat(fd).st_nlink != 1:
            raise ValueError('Final launch lock cannot be a hard link')
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Another final launch owns the local workspace lock') from error
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def launch(run_id, stage='pilot', config_path=None, pilot_manifest=None, wall_seconds=3600,
           shard_index=None, shard_count=None):
    # Protect the check/create/submit sequence from other controllers using
    # this same workspace. Different workspaces or machines do not share this
    # lock and must be coordinated externally.
    if stage == 'final':
        folder = local_run_folder(run_id)
        ledger_quota()  # No local directory is created if Rennes is blocked.
        with _local_final_launch_lock(folder):
            return _launch(run_id, stage, config_path, pilot_manifest, wall_seconds,
                           shard_index, shard_count)
    return _launch(run_id, stage, config_path, pilot_manifest, wall_seconds,
                   shard_index, shard_count)


def _launch(run_id, stage='pilot', config_path=None, pilot_manifest=None, wall_seconds=3600,
            shard_index=None, shard_count=None):
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{3,79}', run_id):
        raise ValueError('Invalid run identifier')
    if type(wall_seconds) is not int or wall_seconds < 300:
        raise ValueError('An explicit walltime of at least five minutes is required')
    if stage not in ('pilot', 'final'):
        raise ValueError('Unknown campaign stage')
    config_path = Path(config_path or ROOT / 'configs/prospective_pilot_v1.json').resolve()
    config = json.loads(config_path.read_text())
    if config.get('stage') != stage:
        raise ValueError('Configuration and requested stage differ')
    if stage == 'final':
        if shard_index is None and shard_count is None:
            shard_index, shard_count = 0, 1
        if (type(shard_index) is not int or type(shard_count) is not int or
            shard_count < 1 or shard_index < 0 or shard_index >= shard_count or
            shard_count > len(config['scene_seeds'])):
            raise ValueError('Final shard index/count must partition the final scene seeds')
    elif shard_index is not None or shard_count is not None:
        raise ValueError('The pilot is not sharded')
    required_bytes, required_inodes = 3 * 1024**3, 10000
    projection = None
    pilot_node = None
    if stage == 'final':
        if not pilot_manifest:
            raise ValueError('Final requires a completed pilot manifest')
        pilot_manifest = Path(pilot_manifest).resolve()
        pilot = json.loads(pilot_manifest.read_text())
        if pilot.get('status') != 'complete' or pilot.get('config', {}).get('stage') != 'pilot':
            raise ValueError('Pilot is not complete')
        if digest(pilot_manifest) != config.get('pilot_manifest_sha256'):
            raise ValueError('Pilot manifest differs from the frozen final protocol')
        pilot_node = pilot_manifest.parent.parent / 'control/node.json'
        node_data = json.loads(pilot_node.read_text())
        expected_packages = {'jax', 'jaxlib', 'flax', 'numpy', 'scipy', 'jaxmarl'}
        if (not node_data.get('python') or not isinstance(node_data.get('versions'), dict)
                or set(node_data['versions']) != expected_packages
                or not all(node_data['versions'].values())):
            raise ValueError('A pilot node receipt with Python and package versions is required')
        sys.path.insert(0, str(ROOT / 'scripts'))
        from run_prospective_campaign import sources
        if sources() != config.get('final_source_sha256'):
            raise ValueError('Scientific sources differ from the frozen final protocol')
        # Submit shards sequentially from this controller so the local
        # accounting below cannot race another launch using this same protocol.
        registered = []
        # Historical outputs are evidence only. New run states live under
        # experiments, but both locations must be read for duplicate shards.
        for root in (ROOT / 'outputs/prospective_grid5000', ROOT / 'experiments/prospective_grid5000'):
            for state_file in root.glob('*/state.json'):
                old = json.loads(state_file.read_text())
                if old.get('stage') == 'final' and old.get('config_sha256') == digest(config_path):
                    if old.get('shard_count') != shard_count:
                        raise ValueError('This frozen protocol already has a different shard count')
                    registered.append(old['shard_index'])
        if shard_index in registered:
            raise ValueError('This protocol/shard is already registered; reconcile it before any retry')
        remaining_jobs = shard_count - len(set(registered))
        if remaining_jobs * 8 * wall_seconds / 3600 > remaining_final_budget() + 1e-10:
            raise ValueError('The remaining final shards exceed the shared core-hour budget')
        pilot_cfg = pilot['config']
        for domain in ('jaxnav', 'brasier'):
            if config[domain] != pilot_cfg[domain]:
                raise ValueError('Per-scene settings differ from pilot; fresh measurement required')
        full_ratio = max(len(config['scene_seeds']) / len(pilot_cfg['scene_seeds']),
                         config['controlled']['count'] / pilot_cfg['controlled']['count'])
        shard_seeds = config['scene_seeds'][shard_index::shard_count]
        ratio = max(len(shard_seeds) / len(pilot_cfg['scene_seeds']),
                    config['controlled']['count'] / pilot_cfg['controlled']['count'] if shard_index == 0 else 0)
        files = [p for p in pilot_manifest.parent.rglob('*') if p.is_file()]
        data_bytes = sum(p.stat().st_size for p in files)
        required_bytes = max(required_bytes, int(data_bytes * full_ratio * 3))
        required_inodes = max(required_inodes, int(len(files) * full_ratio * 3))
        expected_wall = float(pilot['elapsed_seconds']) * ratio * 1.5
        if expected_wall + 180 > wall_seconds:
            raise ValueError('Requested walltime is below the conservative pilot projection')
        projection = {'pilot_seconds': pilot['elapsed_seconds'], 'max_scaling_ratio': ratio,
                      'projected_wall_seconds_with_50_percent_margin': expected_wall,
                      'pilot_output_bytes': data_bytes, 'pilot_output_files': len(files),
                      'full_study_scaling_ratio': full_ratio,
                      'required_bytes': required_bytes, 'required_inodes': required_inodes,
                      'limitation': 'Linear planning estimate, not a resource upper bound'}
    elif pilot_manifest:
        raise ValueError('A pilot must not use a previous pilot manifest')
    # Refuse reused names from the historical tree without changing it.
    historical = ROOT / 'outputs/prospective_grid5000' / run_id
    if historical.exists() or historical.is_symlink():
        raise FileExistsError('Run name already exists in historical read-only evidence')
    ledger_before = ledger_quota()
    before = quota(required_bytes, required_inodes)
    folder = local_run_folder(run_id)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'ledger-quota-before.json', ledger_before)
    save(folder / 'quota-before.json', before)
    archive = folder / 'snapshot.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for item in ITEMS:
            tar.add(ROOT / item, arcname=item, filter=lambda t: None if '__pycache__' in t.name or t.name.endswith('.pyc') else t)
        tar.add(config_path, arcname=f'inputs/{stage}_config.json')
        if stage == 'final':
            tar.add(pilot_manifest, arcname='inputs/pilot_manifest.json')
            tar.add(pilot_node, arcname='inputs/pilot_node.json')
    sys.path.insert(0, str(ROOT / 'scripts'))
    from run_prospective_campaign import sources
    scientific_sources = sources()
    with tarfile.open(archive, 'r:gz') as tar:
        for path, expected in scientific_sources.items():
            try:
                entry = tar.extractfile(path)
            except KeyError as exc:
                raise ValueError(f'Scientific source missing from snapshot: {path}') from exc
            if entry is None or hashlib.sha256(entry.read()).hexdigest() != expected:
                raise ValueError(f'Scientific source changed during snapshot: {path}')
        if hashlib.sha256(tar.extractfile(f'inputs/{stage}_config.json').read()).hexdigest() != digest(config_path):
            raise ValueError('Configuration changed during snapshot')
        if stage == 'final' and hashlib.sha256(tar.extractfile('inputs/pilot_manifest.json').read()).hexdigest() != digest(pilot_manifest):
            raise ValueError('Pilot manifest changed during snapshot')
        if stage == 'final' and hashlib.sha256(tar.extractfile('inputs/pilot_node.json').read()).hexdigest() != digest(pilot_node):
            raise ValueError('Pilot node receipt changed during snapshot')
    save(folder / 'snapshot-source-check.json', {'sources': scientific_sources, 'config_sha256': digest(config_path)})
    sha = digest(archive)
    remote = BASE + '/' + run_id
    allocation_id = 'cora-prospective-' + uuid.uuid4().hex[:16]
    state = {'run_id': run_id, 'remote': remote, 'allocation_id': allocation_id,
             'site': 'nancy', 'snapshot_sha256': sha, 'status': 'preparing',
             'budget_ledger': 'rennes:' + LEDGER, 'cores': 8, 'wall_seconds': wall_seconds,
             'stage': stage, 'config_sha256': digest(config_path),
             'shard_index': shard_index, 'shard_count': shard_count,
             'pilot_manifest_sha256': digest(pilot_manifest) if pilot_manifest else None,
             'pilot_node_sha256': digest(pilot_node) if pilot_node else None,
             'resource_projection': projection}
    save(folder / 'state.json', state)
    # Recheck just before transfer. A later quota change can still make the
    # atomic reservation fail; that preserves the partial staged run.
    save(folder / 'ledger-quota-before-transfer.json', ledger_quota())
    ssh(NANCY, f'mkdir -p {BASE}; mkdir {remote}; mkdir {remote}/control {remote}/snapshot')
    command(['rsync', '-e', 'ssh -o BatchMode=yes -J g5k', str(archive), NANCY + ':' + remote + '/snapshot.tar.gz'])
    check = ssh(NANCY, f'sha256sum {remote}/snapshot.tar.gz').stdout.split()[0]
    if check != sha:
        raise RuntimeError('Snapshot transfer checksum mismatch; do not submit')
    ssh(NANCY, f'tar -xzf {remote}/snapshot.tar.gz -C {remote}/snapshot')
    save(folder / 'quota-before-submission.json', quota(required_bytes, required_inodes))
    save(folder / 'ledger-quota-before-reservation.json', ledger_quota())
    state['status'] = 'reserving'
    save(folder / 'state.json', state)
    save(folder / 'ledger-reservation.json', ledger('reserve', allocation_id, stage=stage, seconds=wall_seconds))
    state['status'] = 'submitting'
    save(folder / 'state.json', state)
    # All currently available Nancy production CPU models advertise AVX;
    # the job checks the allocated node explicitly before importing JAX.
    hours, remainder = divmod(wall_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    config_rel = f'inputs/{stage}_config.json'
    pilot_rel = 'inputs/pilot_manifest.json' if stage == 'final' else 'none'
    index_arg = str(shard_index) if stage == 'final' else 'none'
    count_arg = str(shard_count) if stage == 'final' else 'none'
    node_arg = 'inputs/pilot_node.json' if stage == 'final' else 'none'
    command_line = ('bash ' + remote + '/snapshot/scripts/prospective_grid5000_job.sh ' + remote
                    + '/snapshot ' + remote + '/output ' + remote + '/control ' + config_rel + ' '
                    + pilot_rel + ' ' + index_arg + ' ' + count_arg + ' ' + node_arg)
    job = (f'oarsub -n {allocation_id} -l host=1/core=8,walltime={hours:02}:{minutes:02}:{seconds:02} '
           f'-O {remote}/control/oar.stdout -E {remote}/control/oar.stderr '
           f'{shellquote(command_line)}')
    result = ssh(NANCY, job, check=False)
    (folder / 'oarsub.stdout').write_text(result.stdout)
    (folder / 'oarsub.stderr').write_text(result.stderr)
    (folder / 'oarsub.exitcode').write_text(str(result.returncode) + '\n')
    job_id = _single_submitted_job_id(result.returncode, result.stdout)
    state.update(status='submitted', job_id=job_id)
    save(folder / 'state.json', state)
    print(json.dumps(state, indent=2))


def status(run_id, retrieve=False):
    folder = local_run_folder(run_id)
    historical = ROOT / 'outputs/prospective_grid5000' / run_id
    if historical.exists() or historical.is_symlink():
        raise ValueError('Historical read-only run name cannot be monitored as a new run')
    _check_status_paths(folder, retrieve)
    state = json.loads((folder / 'state.json').read_text())
    if 'job_id' not in state:
        raise RuntimeError('No unambiguous job ID; inspect the scheduler by allocation_id')
    if (state.get('run_id') != run_id or state.get('site') != 'nancy'
            or state.get('remote') != BASE + '/' + run_id
            or type(state['job_id']) is not int or state['job_id'] < 1
            or not isinstance(state.get('allocation_id'), str)
            or not re.fullmatch(r'cora-prospective-[0-9a-f]{16}', state['allocation_id'])):
        raise ValueError('New run state has an invalid identity or scheduler job')
    result = ssh(NANCY, f'oarstat -f -j {state["job_id"]} -J')
    raw = json.loads(result.stdout)
    info = _confirmed_oar_info(raw, state)
    save(folder / 'oar-status.json', info)
    current = info.get('state')
    if current in ('Terminated', 'Error'):
        start, stop = info.get('startTime', info.get('start_time')), info.get('stopTime', info.get('stop_time'))
        if start and stop and float(stop) >= float(start):
            save(folder / 'ledger-settlement.json', ledger('finish', state['allocation_id'], elapsed=float(stop)-float(start)))
        state['status'] = current
        save(folder / 'state.json', state)
    if retrieve:
        dest = folder / 'remote'
        dest.mkdir(exist_ok=True)
        command(['rsync', '-a', '--partial', '-e', 'ssh -o BatchMode=yes -J g5k',
                 NANCY + ':' + state['remote'] + '/control', str(dest)])
        _check_status_paths(folder, True)
        present = ssh(NANCY, f'test -d {state["remote"]}/output', check=False)
        if present.returncode == 0:
            command(['rsync', '-a', '--partial', '-e', 'ssh -o BatchMode=yes -J g5k',
                     NANCY + ':' + state['remote'] + '/output', str(dest)])
            _check_status_paths(folder, True)
        elif present.returncode != 1:
            raise RuntimeError('Cannot establish whether remote scientific output exists; controls were retrieved')
        if present.returncode == 0:
            save(folder / 'retrieval-verification.json', verify_retrieved(folder, state))
    print(json.dumps({'job_id': state['job_id'], 'state': current, 'exit_code': info.get('exit_code'),
                      'start_time': info.get('startTime', info.get('start_time')),
                      'stop_time': info.get('stopTime', info.get('stop_time'))}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['launch', 'status', 'retrieve'])
    p.add_argument('run_id')
    p.add_argument('--stage', choices=['pilot', 'final'], default='pilot')
    p.add_argument('--config')
    p.add_argument('--pilot-manifest')
    p.add_argument('--wall-seconds', type=int, default=3600)
    p.add_argument('--shard-index', type=int)
    p.add_argument('--shard-count', type=int)
    args = p.parse_args()
    if args.action == 'launch':
        launch(args.run_id, args.stage, args.config, args.pilot_manifest, args.wall_seconds,
               args.shard_index, args.shard_count)
    else:
        status(args.run_id, args.action == 'retrieve')

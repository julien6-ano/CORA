"""Durable records and portable snapshots. No simulator or learning imports."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import uuid

SCHEMA = 1
ROOT = Path(__file__).resolve().parents[3]


def now():
    return datetime.now(timezone.utc).isoformat()


def json_default(value):
    if hasattr(value, 'tolist'):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.writing-' + uuid.uuid4().hex)
    with temporary.open('w') as stream:
        json.dump(data, stream, indent=2, default=json_default, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def append_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        stream.write(json.dumps(data, default=json_default, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def identity(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=json_default).encode()).hexdigest()


def safe_relative(name):
    p = Path(name)
    if p.is_absolute() or not p.parts or any(x in ('..', '.') for x in p.parts) or '\\' in name:
        raise ValueError('Unsafe bundle path: ' + name)
    return p


def run_id(name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}', name):
        raise ValueError('Run ID must be a portable directory name')
    return name


@contextmanager
def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('Another process owns ' + str(path)) from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def checked_files(folder):
    folder = Path(folder)
    files = {}
    for p in sorted(folder.rglob('*')):
        if p.is_symlink():
            raise ValueError('Symlinks are not portable trace records: ' + str(p))
        if p.is_file() and p.name != 'COMPLETED.json' and '.writing-' not in p.name:
            files[str(p.relative_to(folder))] = digest(p)
    return files


def seal(folder, summary):
    atomic_json(Path(folder) / 'COMPLETED.json', {'schema_version': SCHEMA,
                'summary': summary, 'files': checked_files(folder), 'completed_utc': now()})


def verify_unit(folder):
    folder = Path(folder)
    record = read_json(folder / 'COMPLETED.json')
    if record.get('schema_version') != SCHEMA:
        raise ValueError('Unsupported unit format')
    for name, expected in record['files'].items():
        p = folder / safe_relative(name)
        if p.is_symlink() or not p.is_file() or digest(p) != expected:
            raise ValueError('Missing or altered unit file: ' + str(p))
    if set(checked_files(folder)) != set(record['files']):
        raise ValueError('Unrecorded unit files: ' + str(folder))
    return record['summary']


def attempt(task):
    task = Path(task)
    task.mkdir(parents=True, exist_ok=True)
    for old in task.glob('attempt-*'):
        status = old / 'status.json'
        if status.exists() and read_json(status).get('state') == 'running':
            atomic_json(status, {'state': 'interrupted', 'observed_utc': now(),
                        'note': 'Not counted as a completed procedure; durable chunks retained.'})
    result = task / ('attempt-' + uuid.uuid4().hex)
    result.mkdir()
    atomic_json(result / 'status.json', {'state': 'running', 'started_utc': now()})
    return result


def source_files():
    found = []
    for directory in ('src', 'configs', 'scripts', 'tests', 'third_party/brasier'):
        found.extend(p for p in (ROOT / directory).rglob('*') if p.is_file()
                     and '__pycache__' not in p.parts and p.suffix not in ('.pyc', '.log'))
    for pattern in ('*.toml', 'requirements*', 'run_*.sh'):
        found.extend(p for p in ROOT.glob(pattern) if p.is_file())
    if (ROOT / 'paper/aamas').exists():
        found.extend(p for p in (ROOT / 'paper/aamas').rglob('*') if p.is_file() and p.suffix in ('.tex', '.cls', '.bst', '.bib', '.py', '.pdf', '.json') and p.name != 'paper.pdf')
    if (ROOT / 'paper/constrained2028').exists():
        found.extend(p for p in (ROOT / 'paper/constrained2028').rglob('*') if p.is_file() and p.suffix in ('.tex', '.bib', '.py', '.json', '.pdf') and p.name != 'paper.pdf')
    for name in ('paper/icaps/augmentation_theory.tex','docs/augmentation_priority_dossier.md','docs/augmentation_campaign.md'):
        if (ROOT/name).is_file():found.append(ROOT/name)
    return sorted(set(found))


def sources_identity():
    return {str(p.relative_to(ROOT)): digest(p) for p in source_files()}


def command(args):
    try:
        return subprocess.check_output(args, cwd=ROOT, stderr=subprocess.STDOUT,
                                       text=True, timeout=15).strip()
    except (OSError, subprocess.SubprocessError) as error:
        return 'unavailable: ' + str(error)


def environment(backend):
    import jax
    import jaxmarl
    native_root=Path(jaxmarl.__file__).resolve().parent
    native_hashes={str(p.relative_to(native_root)):digest(p) for p in native_root.rglob('*.py')}
    devices = jax.devices()
    wanted = 'gpu' if backend == 'gpu' else 'cpu'
    if not devices or any(d.platform != wanted for d in devices):
        raise ValueError('Requested backend unavailable: ' + backend)
    return {'captured_utc': now(), 'scope': 'execution-time server session',
            'argv': sys.argv, 'python': sys.version, 'platform': platform.platform(),
            'architecture': platform.machine(), 'logical_cpus': os.cpu_count(),
            'cpu_affinity':sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
            'scheduler':{k:v for k,v in os.environ.items() if k.startswith('OAR_')},
            'cpu_info': Path('/proc/cpuinfo').read_text() if Path('/proc/cpuinfo').exists() else None,
            'memory_info': Path('/proc/meminfo').read_text() if Path('/proc/meminfo').exists() else None,
            'backend': backend, 'devices': [str(d) for d in devices],
            'jax_x64': bool(jax.config.jax_enable_x64),
            'matmul_precision':str(jax.config.jax_default_matmul_precision),
            'jaxmarl_source_sha256':identity(native_hashes),
            'jaxmarl_revision':command(['git','-C',str(native_root),'rev-parse','HEAD']),
            'jaxmarl_worktree_status':command(['git','-C',str(native_root),'status','--porcelain']),
            'deployment':read_json(ROOT/'deployment.json') if (ROOT/'deployment.json').exists() else None,
            'gpu_driver': command(['nvidia-smi']),
            'git_revision': command(['git', 'rev-parse', 'HEAD']),
            'git_status': command(['git', 'status', '--porcelain']),
            'thread_settings': {k: os.environ.get(k) for k in
                ('JAX_PLATFORMS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                 'MKL_NUM_THREADS', 'XLA_PYTHON_CLIENT_PREALLOCATE')},
            'packages': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}}


def inventory(root):
    root = Path(root)
    entries = []
    manifest = read_json(root / 'run_manifest.json')
    if manifest['config']['version']=='augmentation-v1':
        from cora.reconfiguration.protocols import expected_results
    elif manifest['config']['version']=='constrained-v2':
        from cora.constrained.protocols import expected_results
    else:
        from cora.server.protocols import expected_results
    if manifest['expected_results']!=expected_results(manifest['config']) or len(set(manifest['expected_results']))!=len(manifest['expected_results']):
        raise ValueError('Expected coverage differs from frozen protocol')
    for relative in manifest['expected_results']:
        path = root / safe_relative(relative)
        if path.exists() and (path.parent / 'COMPLETED.json').exists():
            verify_unit(path.parent)
            entries.append(relative)
    return {'expected': len(manifest['expected_results']), 'completed': len(entries),
            'complete': len(entries) == len(manifest['expected_results']), 'results': entries}


def export_records(root):
    """Stream paths and prune the previous export before descending."""
    root=Path(root)
    for directory, directories, names in os.walk(root,followlinks=False):
        current=Path(directory)
        if current==root:directories[:]=[d for d in directories if d!='export']
        directories.sort()
        for name in directories:
            if (current/name).is_symlink():raise ValueError('Cannot export symlink directories')
        for name in sorted(names):
            yield current/name


def export_bundle(root):
    """Snapshot every unique record, including shards, logs and partial attempts."""
    root = Path(root).resolve()
    manifest = read_json(root / 'run_manifest.json')
    destination = root / 'export'
    destination.mkdir(exist_ok=True)
    with lock(root / 'export.lock'):
        files = {}
        for orphan in (destination / 'payload').rglob('*.copying'):
            orphan.unlink()
        for src in export_records(root):
            rel = src.relative_to(root)
            if rel.parts[0] == 'export' or src.name.endswith('.lock') or '.writing-' in src.name:
                continue
            if src.is_symlink():
                raise ValueError('Cannot export symlinks')
            if not src.is_file():
                continue
            dest = destination / 'payload' / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            temporary = dest.with_name(dest.name + '.copying')
            # Copy first, hash the snapshot, never assume a live log is immutable.
            shutil.copyfile(src, temporary)
            with temporary.open('rb') as stream:os.fsync(stream.fileno())
            os.replace(temporary, dest)
            files[str(rel)] = {'sha256': digest(dest), 'bytes': dest.stat().st_size}
        payload = destination / 'payload'
        coverage = inventory(payload)
        atomic_json(destination / 'bundle.json', {
            'schema_version': SCHEMA, 'run_id': manifest['run_id'],
            'run_fingerprint': manifest['fingerprint'], 'exported_utc': now(),
            'coverage': coverage, 'files': files,
            'partial_records': 'Unsealed attempts/chunks are retained but never counted as completed.'})
    return destination


def verify_bundle(bundle):
    bundle = Path(bundle).resolve()
    record = read_json(bundle / 'bundle.json')
    if record.get('schema_version') != SCHEMA:
        raise ValueError('Unsupported bundle format')
    run_id(record['run_id'])
    if any(p.is_symlink() for p in (bundle / 'payload').rglob('*')):
        raise ValueError('Symlinks are forbidden in bundles')
    for name, expected in record['files'].items():
        p = bundle / 'payload' / safe_relative(name)
        if p.is_symlink() or not p.is_file() or p.stat().st_size != expected['bytes'] or digest(p) != expected['sha256']:
            raise ValueError('Missing or altered exported file: ' + name)
    actual = {str(p.relative_to(bundle / 'payload')) for p in (bundle / 'payload').rglob('*') if p.is_file()}
    if actual != set(record['files']):
        raise ValueError('Unexpected files in exported payload')
    manifest = read_json(bundle / 'payload/run_manifest.json')
    expected_identity=identity({'config':manifest['config'],'sources':manifest['source_hashes'],'backend':manifest['backend'],'schema':SCHEMA})
    if expected_identity!=manifest['fingerprint']:
        raise ValueError('Run fingerprint does not match frozen inputs')
    for name,expected in manifest['source_hashes'].items():
        key='sources/'+str(safe_relative(name))
        if key not in record['files'] or record['files'][key]['sha256']!=expected:
            raise ValueError('Frozen source snapshot mismatch: '+name)
    if manifest['run_id'] != record['run_id'] or manifest['fingerprint'] != record['run_fingerprint']:
        raise ValueError('Run identity mismatch')
    if inventory(bundle / 'payload') != record['coverage']:
        raise ValueError('Coverage mismatch')
    return record


def import_bundle(bundle, destination):
    bundle = Path(bundle).resolve()
    record = verify_bundle(bundle)
    destination = Path(destination).resolve() / record['run_id']
    destination.mkdir(parents=True, exist_ok=True)
    with lock(destination / 'import.lock'):
        old_manifest = destination / 'run_manifest.json'
        if old_manifest.exists() and read_json(old_manifest)['fingerprint'] != record['run_fingerprint']:
            raise ValueError('Existing run identity conflict')
        # All conflicts are detected before copying any file. Live logs/snapshots
        # may only grow with an identical prefix; immutable completed files may not.
        updates = []
        histories = []
        for name, expected in record['files'].items():
            src = bundle / 'payload' / safe_relative(name)
            dst = destination / safe_relative(name)
            if dst.is_symlink() or not dst.resolve().is_relative_to(destination):
                raise ValueError('Import target is a symlink')
            if dst.exists() and digest(dst) != expected['sha256']:
                growable = name.endswith('.jsonl') or name.endswith('.log')
                mutable = Path(name).name in ('status.json', 'coverage.json', 'analysis_index.json', 'chunks.json')
                if not mutable and (not growable or not src.read_bytes().startswith(dst.read_bytes())):
                    raise ValueError('Import conflict: ' + name)
                if mutable:
                    history = destination / 'import_history' / identity(record) / safe_relative(name)
                    histories.append((dst, history))
            updates.append((src, dst))
        for src, history in histories:
            history.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, history)
        for src, dst in updates:
            if dst.exists() and digest(dst) == digest(src):
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            temporary = dst.with_name(dst.name + '.importing')
            shutil.copyfile(src, temporary)
            with temporary.open('rb') as stream:os.fsync(stream.fileno())
            os.replace(temporary, dst)
        receipts = destination / 'import_receipts'
        atomic_json(receipts / (identity(record) + '.json'), record)
    return destination

"""Exhaustive research bundles and verified, idempotent portable imports."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import os
import uuid

from cora.server.storage import digest, now

FORMAT = 'cora-characterization-research-v1'


def safe_path(name):
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or '..' in path.parts or '.' in path.parts:
        raise ValueError('Unsafe archive path: ' + name)
    return path


def export_archive(root, files, destination):
    root, destination = Path(root), Path(destination)
    selected = sorted(set(str(safe_path(str(p))) for p in files))
    for name in selected:
        source = root / name
        if not source.is_file() or source.is_symlink():
            raise ValueError('Missing or nonregular archive source: ' + name)
    inventory = {name: digest(root / name) for name in selected}
    manifest = {'format': FORMAT, 'created_utc': now(), 'files': inventory,
                'scope': 'full research artifact; unique logs and numerical traces retained',
                'submitted': False, 'ready_to_submit': False}
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise ValueError('Use a new archive version')
    temporary = destination.with_name(destination.name + '.writing-' + uuid.uuid4().hex)
    with tarfile.open(temporary, 'w:gz', compresslevel=5) as archive:
        blob = (json.dumps(manifest, indent=2) + '\n').encode()
        info = tarfile.TarInfo('ARCHIVE_MANIFEST.json'); info.size = len(blob)
        archive.addfile(info, io.BytesIO(blob))
        for name in selected:
            archive.add(root / name, arcname=name, recursive=False)
    verify_archive(temporary)
    os.replace(temporary, destination)
    return {**manifest, 'archive_sha256': digest(destination),
            'archive_bytes': destination.stat().st_size}


def verify_archive(path):
    with tarfile.open(path, 'r:gz') as archive:
        entries = archive.getmembers()
        names = [m.name for m in entries]
        if len(names) != len(set(names)) or 'ARCHIVE_MANIFEST.json' not in names:
            raise ValueError('Missing manifest or duplicate archive members')
        for member in entries:
            safe_path(member.name)
            if not member.isfile():
                raise ValueError('Only regular archive files are accepted')
        manifest = json.load(archive.extractfile('ARCHIVE_MANIFEST.json'))
        if manifest.get('format') != FORMAT:
            raise ValueError('Unsupported archive format')
        if set(names) != {'ARCHIVE_MANIFEST.json', *manifest['files']}:
            raise ValueError('Missing or undeclared archive member')
        for name, expected in manifest['files'].items():
            safe_path(name)
            stream = archive.extractfile(name)
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            if actual != expected:
                raise ValueError('Altered archive member: ' + name)
    return manifest


def import_archive(path, destination):
    """Check every input and conflict before atomically publishing any new file."""
    manifest = verify_archive(path)
    destination = Path(destination)
    for name, expected in manifest['files'].items():
        target = destination / safe_path(name)
        # A symlink in any existing parent is also an escape from the import.
        if target.is_symlink() or any(p.is_symlink() for p in target.parents):
            raise ValueError('Symlink in import destination')
        if target.exists() and (not target.is_file() or digest(target) != expected):
            raise ValueError('Import conflict: ' + name)
    copied = identical = 0
    with tarfile.open(path, 'r:gz') as archive:
        for name, expected in manifest['files'].items():
            target = destination / name
            if target.exists():
                identical += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + '.writing-' + uuid.uuid4().hex)
            with archive.extractfile(name) as source, temporary.open('wb') as stream:
                for chunk in iter(lambda: source.read(1024 * 1024), b''):
                    stream.write(chunk)
                stream.flush(); os.fsync(stream.fileno())
            if digest(temporary) != expected:
                raise ValueError('Transfer changed during import: ' + name)
            # Preserve ordinary source/script permissions, never special bits.
            os.chmod(temporary, archive.getmember(name).mode & 0o777)
            os.replace(temporary, target); copied += 1
    return {'format': FORMAT, 'copied_files': copied, 'identical_files': identical,
            'server_provenance_modified': False, 'new_simulated_episodes': 0}

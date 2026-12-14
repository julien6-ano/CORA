"""Remote transport gates: these tests never contact OAR or Grid'5000."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import types

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('prospective_grid5000_transport', ROOT / 'scripts/prospective_grid5000.py')
transport = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transport)
node_spec = importlib.util.spec_from_file_location('prospective_node', ROOT / 'scripts/check_prospective_node.py')
node = importlib.util.module_from_spec(node_spec)
node_spec.loader.exec_module(node)
sys.modules.setdefault('prospective_grid5000', transport)
sys.modules.setdefault('check_prospective_node', node)
watch_spec = importlib.util.spec_from_file_location('prospective_watch', ROOT / 'scripts/watch_prospective_grid5000.py')
watch = importlib.util.module_from_spec(watch_spec)
watch_spec.loader.exec_module(watch)


def test_node_version_comparison_rejects_mismatch():
    pilot = {'python': '3.12.12', 'versions': {'jax': '0.4.38'}}
    assert node.differences(dict(pilot), pilot) == {}
    assert 'versions' in node.differences({'python': '3.12.12', 'versions': {'jax': '0.5.0'}}, pilot)
    assert 'python' in node.differences({'python': '3.13', 'versions': {'jax': '0.4.38'}}, pilot)


@pytest.mark.parametrize('code,stdout', [
    (1, 'OAR_JOB_ID=42\n'), (0, ''), (0, 'OAR_JOB_ID=0\n'),
    (0, 'OAR_JOB_ID=42\nOAR_JOB_ID=43\n'),
    (0, 'OAR_JOB_ID=42\nOAR_JOB_ID=42\n'),
])
def test_submission_acknowledgement_rejects_ambiguous_jobs(code, stdout):
    with pytest.raises(RuntimeError, match='Submission ambiguous or failed'):
        transport._single_submitted_job_id(code, stdout)


def test_submission_acknowledgement_accepts_one_positive_job():
    assert transport._single_submitted_job_id(0, 'notice\nOAR_JOB_ID=42\n') == 42


def test_monitor_retrieves_terminal_but_never_submits(tmp_path, monkeypatch):
    monkeypatch.setattr(watch, 'ROOT', tmp_path)
    run = 'final-shard-1'
    folder = tmp_path / 'outputs/prospective_grid5000' / run
    (folder / 'remote/control').mkdir(parents=True)
    expected_node = {'python': '3.12', 'versions': {'jax': '0.4'}}
    (folder / 'remote/control/node.json').write_text(json.dumps(expected_node))
    (folder / 'oar-status.json').write_text(json.dumps({'id': 42, 'state': 'Terminated', 'exit_code': 0}))
    (folder / 'retrieval-verification.json').write_text(json.dumps({'status': 'verified'}))
    calls = []
    monkeypatch.setattr(watch.transport, 'status', lambda rid, retrieve=False: calls.append((rid, retrieve)))
    monkeypatch.setattr(watch.transport, 'launch', lambda *args: pytest.fail('A monitor must never submit'))
    result = watch.poll_one(run, expected_node)
    assert result['outcome'] == 'verified'
    assert calls == [(run, False), (run, True)]
    (folder / 'oar-status.json').write_text(json.dumps({'id': 42, 'state': 'Terminated', 'exit_code': 1}))
    assert watch.poll_one(run, expected_node)['outcome'] == 'failed_preserved'


def test_quota_rejects_soft_limit_even_during_grace(monkeypatch):
    report = 'nfs:/export/home 26000000* 25000000 100000000 2000000000 1 0 10000000 0\n'
    monkeypatch.setattr(transport, 'ssh', lambda *a, **k: subprocess.CompletedProcess(a, 1, report, ''))
    with pytest.raises(RuntimeError, match='soft quota exceeded'):
        transport.quota()


def test_nancy_quota_command_does_not_mask_quota_failure(monkeypatch):
    report = 'nfs:/export/home 100 25000000 100000000 0 100 0 10000000 0\n'
    calls = []
    def fake_ssh(host, command, **kwargs):
        calls.append((host, command))
        return subprocess.CompletedProcess([], 0, report, '')
    monkeypatch.setattr(transport, 'ssh', fake_ssh)
    transport.quota()
    assert calls == [(transport.NANCY, 'quota -w -p && df -B1 "$HOME" && df -i "$HOME"')]


def test_ledger_quota_is_read_only_and_refuses_soft_quota(monkeypatch):
    report = ('nfs:/export/home 33787676* 25000000 100000000 1796574782 296166 0 10000000 0\n'
              'CORA_LEDGER_BYTES 33145\nCORA_LEDGER_CODE_READABLE\n')
    calls = []
    def fake_ssh(host, command, **kwargs):
        calls.append((host, command))
        return subprocess.CompletedProcess([], 0, report, '')
    monkeypatch.setattr(transport, 'ssh', fake_ssh)
    with pytest.raises(RuntimeError, match='soft quota exceeded'):
        transport.ledger_quota()
    assert len(calls) == 1 and calls[0][0] == transport.RENNES
    assert calls[0][1].startswith('quota -w -p && stat ')
    assert all(word not in calls[0][1] for word in ('mkdir', 'rsync', 'oarsub', 'touch'))


def test_ledger_quota_requires_ledger_and_code_and_space(monkeypatch):
    def reply(text):
        monkeypatch.setattr(transport, 'ssh', lambda *a, **k: subprocess.CompletedProcess(a, 0, text, ''))
    good = 'nfs:/export/home 100 25000000 100000000 0 100 0 10000000 0\n'
    reply(good)
    with pytest.raises(RuntimeError, match='Cannot establish'):
        transport.ledger_quota()
    reply(good + 'CORA_LEDGER_BYTES 33145\nCORA_LEDGER_CODE_READABLE\n')
    result = transport.ledger_quota()
    assert result['ledger_bytes'] == 33145 and result['minimum_reserve_bytes'] == 1024**2
    reply('nfs:/export/home 24999999 25000000 100000000 0 100 0 10000000 0\n'
          'CORA_LEDGER_BYTES 33145\nCORA_LEDGER_CODE_READABLE\n')
    with pytest.raises(RuntimeError, match='Insufficient verified'):
        transport.ledger_quota()


def test_quota_checks_refuse_success_looking_output_from_failed_ssh(monkeypatch):
    good = 'nfs:/export/home 100 25000000 100000000 0 100 0 10000000 0\n'
    marker = 'CORA_LEDGER_BYTES 33145\nCORA_LEDGER_CODE_READABLE\n'
    monkeypatch.setattr(transport, 'ssh', lambda *a, **k:
                        subprocess.CompletedProcess(a, 255, good + marker, 'connection lost'))
    with pytest.raises(RuntimeError, match='Rennes ledger quota command failed'):
        transport.ledger_quota()
    with pytest.raises(RuntimeError, match='Nancy quota command failed'):
        transport.quota()


def test_ledger_failure_precedes_local_creation_or_nancy_transfer(tmp_path, monkeypatch):
    monkeypatch.setattr(transport, 'ROOT', tmp_path)
    config = tmp_path / 'pilot.json'
    config.write_text(json.dumps({'stage': 'pilot'}))
    def blocked():
        raise RuntimeError('Rennes ledger home soft quota exceeded; no transfer')
    monkeypatch.setattr(transport, 'ledger_quota', blocked)
    monkeypatch.setattr(transport, 'ssh', lambda *a, **k: pytest.fail('must not transfer'))
    with pytest.raises(RuntimeError, match='soft quota exceeded'):
        transport.launch('pilot-blocked-01', config_path=config)
    assert not (tmp_path / 'outputs').exists()
    assert not (tmp_path / 'experiments').exists()


def test_run_folder_rejects_protected_or_external_symlink(tmp_path, monkeypatch):
    monkeypatch.setattr(transport, 'ROOT', tmp_path)
    (tmp_path / 'experiments').symlink_to(tmp_path / 'outputs', target_is_directory=True)
    with pytest.raises(ValueError, match='symlinks'):
        transport.local_run_folder('pilot-safe-01')
    (tmp_path / 'experiments').unlink()
    (tmp_path / 'experiments').mkdir()
    (tmp_path / 'experiments/prospective_grid5000').symlink_to(tmp_path / 'outputs', target_is_directory=True)
    with pytest.raises(ValueError, match='symlinks'):
        transport.local_run_folder('pilot-safe-01')


def test_status_refuses_legacy_collision_and_malformed_job_before_ssh(tmp_path, monkeypatch):
    monkeypatch.setattr(transport, 'ROOT', tmp_path)
    monkeypatch.setattr(transport, 'ssh', lambda *a, **k: pytest.fail('must not contact scheduler'))
    run = 'pilot-safe-01'
    new = tmp_path / 'experiments/prospective_grid5000' / run
    new.mkdir(parents=True)
    state = {'run_id': run, 'site': 'nancy', 'remote': transport.BASE + '/' + run,
             'job_id': '42; touch bad', 'allocation_id': 'cora-prospective-0123456789abcdef'}
    (new / 'state.json').write_text(json.dumps(state))
    with pytest.raises(ValueError, match='invalid identity'):
        transport.status(run)
    state['job_id'] = 42
    (new / 'state.json').write_text(json.dumps(state))
    (tmp_path / 'outputs/prospective_grid5000' / run).mkdir(parents=True)
    with pytest.raises(ValueError, match='Historical read-only'):
        transport.status(run)


def test_status_refuses_even_dangling_historical_name(tmp_path, monkeypatch):
    monkeypatch.setattr(transport, 'ROOT', tmp_path)
    monkeypatch.setattr(transport, 'ssh', lambda *a, **k: pytest.fail('must not contact scheduler'))
    run = 'pilot-safe-01'
    historical = tmp_path / 'outputs/prospective_grid5000'
    historical.mkdir(parents=True)
    (historical / run).symlink_to(tmp_path / 'missing')
    with pytest.raises(ValueError, match='Historical read-only'):
        transport.status(run)


@pytest.mark.parametrize('bad_field,bad_value', [
    ('id', 43), ('id', True), ('name', 'another-allocation'),
    ('owner', 'another-user'), ('owner', None),
])
def test_status_refuses_mismatched_scheduler_identity_before_any_write(
        tmp_path, monkeypatch, bad_field, bad_value):
    monkeypatch.setattr(transport, 'ROOT', tmp_path)
    run = 'pilot-safe-01'
    folder = tmp_path / 'experiments/prospective_grid5000' / run
    folder.mkdir(parents=True)
    allocation = 'cora-prospective-0123456789abcdef'
    state = {'run_id': run, 'site': 'nancy', 'remote': transport.BASE + '/' + run,
             'job_id': 42, 'allocation_id': allocation}
    state_file = folder / 'state.json'
    state_file.write_text(json.dumps(state))
    info = {'id': 42, 'name': allocation, 'owner': 'jsoule', 'state': 'Terminated',
            'startTime': 100, 'stopTime': 200}
    info[bad_field] = bad_value
    monkeypatch.setattr(transport, 'ssh', lambda *a, **k:
                        subprocess.CompletedProcess(a, 0, json.dumps({'42': info}), ''))
    monkeypatch.setattr(transport, 'ledger', lambda *a, **k: pytest.fail('must not settle'))
    monkeypatch.setattr(transport, 'command', lambda *a, **k: pytest.fail('must not retrieve'))
    with pytest.raises(ValueError, match='Scheduler job identity'):
        transport.status(run, retrieve=True)
    assert json.loads(state_file.read_text()) == state
    assert sorted(p.name for p in folder.iterdir()) == ['state.json']


def test_status_settles_only_matching_scheduler_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(transport, 'ROOT', tmp_path)
    run = 'pilot-safe-01'
    folder = tmp_path / 'experiments/prospective_grid5000' / run
    folder.mkdir(parents=True)
    allocation = 'cora-prospective-0123456789abcdef'
    state = {'run_id': run, 'site': 'nancy', 'remote': transport.BASE + '/' + run,
             'job_id': 42, 'allocation_id': allocation}
    (folder / 'state.json').write_text(json.dumps(state))
    info = {'id': 42, 'name': allocation, 'owner': 'jsoule', 'state': 'Terminated',
            'startTime': 100, 'stopTime': 200}
    monkeypatch.setattr(transport, 'ssh', lambda *a, **k:
                        subprocess.CompletedProcess(a, 0, json.dumps({'42': info}), ''))
    calls = []
    monkeypatch.setattr(transport, 'ledger', lambda *a, **k: calls.append((a, k)) or {'ok': True})
    transport.status(run)
    assert calls == [(('finish', allocation), {'elapsed': 100.0})]
    assert json.loads((folder / 'state.json').read_text())['status'] == 'Terminated'


def test_status_rejects_symlinked_run_or_status_file_before_scheduler(tmp_path, monkeypatch):
    monkeypatch.setattr(transport, 'ROOT', tmp_path)
    monkeypatch.setattr(transport, 'ssh', lambda *a, **k: pytest.fail('must not contact scheduler'))
    runs = tmp_path / 'experiments/prospective_grid5000'
    safe = runs / 'real-folder'
    safe.mkdir(parents=True)
    (runs / 'pilot-link-01').symlink_to(safe, target_is_directory=True)
    with pytest.raises(ValueError, match='Run directory cannot be a symlink'):
        transport.status('pilot-link-01')
    (safe / 'state.json').symlink_to(tmp_path / 'protected.json')
    with pytest.raises(ValueError, match='Status file cannot be a symlink'):
        transport.status('real-folder')


def test_status_rejects_hardlinked_file_before_scheduler(tmp_path, monkeypatch):
    import os
    monkeypatch.setattr(transport, 'ROOT', tmp_path)
    monkeypatch.setattr(transport, 'ssh', lambda *a, **k: pytest.fail('must not contact scheduler'))
    run = 'pilot-safe-01'
    folder = tmp_path / 'experiments/prospective_grid5000' / run
    folder.mkdir(parents=True)
    protected = tmp_path / 'outputs' / 'evidence.json'
    protected.parent.mkdir()
    protected.write_text('unchanged')
    os.link(protected, folder / 'oar-status.json')
    with pytest.raises(ValueError, match='Status file cannot be a hard link'):
        transport.status(run)
    assert protected.read_text() == 'unchanged'


@pytest.mark.parametrize('link_path', ['remote', 'remote/control', 'remote/output/inside'])
def test_retrieval_rejects_preexisting_symlinks_before_scheduler(tmp_path, monkeypatch, link_path):
    monkeypatch.setattr(transport, 'ROOT', tmp_path)
    monkeypatch.setattr(transport, 'ssh', lambda *a, **k: pytest.fail('must not contact scheduler'))
    run = 'pilot-safe-01'
    folder = tmp_path / 'experiments/prospective_grid5000' / run
    folder.mkdir(parents=True)
    target = tmp_path / 'outputs'
    target.mkdir()
    link = folder / link_path
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match='Retrieval (directory|tree)'):
        transport.status(run, retrieve=True)


@pytest.mark.parametrize('relative', ['remote/control/unit.json', 'remote/output/nested/unit.json'])
def test_retrieval_rejects_hardlinked_evidence_before_scheduler(tmp_path, monkeypatch, relative):
    import os
    import stat

    monkeypatch.setattr(transport, 'ROOT', tmp_path)
    monkeypatch.setattr(transport, 'ssh', lambda *a, **k: pytest.fail('must not contact scheduler'))
    run = 'pilot-safe-01'
    folder = tmp_path / 'experiments/prospective_grid5000' / run
    target = folder / relative
    target.parent.mkdir(parents=True)
    protected = tmp_path / 'outputs/evidence.json'
    protected.parent.mkdir()
    protected.write_text('{}\n')
    protected.chmod(0o644)
    os.link(protected, target)
    # rsync -a may change the mode even when the file content is unchanged.
    with pytest.raises(ValueError, match='Retrieval tree cannot contain hard-linked files'):
        transport.status(run, retrieve=True)
    assert protected.read_text() == '{}\n'
    assert stat.S_IMODE(protected.stat().st_mode) == 0o644
    assert protected.stat().st_ino == target.stat().st_ino


def test_retrieval_rejects_link_introduced_by_control_transfer(tmp_path, monkeypatch):
    monkeypatch.setattr(transport, 'ROOT', tmp_path)
    run = 'pilot-safe-01'
    folder = tmp_path / 'experiments/prospective_grid5000' / run
    folder.mkdir(parents=True)
    allocation = 'cora-prospective-0123456789abcdef'
    state = {'run_id': run, 'site': 'nancy', 'remote': transport.BASE + '/' + run,
             'job_id': 42, 'allocation_id': allocation}
    (folder / 'state.json').write_text(json.dumps(state))
    info = {'id': 42, 'name': allocation, 'owner': 'jsoule', 'state': 'Running'}
    calls = []
    monkeypatch.setattr(transport, 'ssh', lambda *a, **k:
                        subprocess.CompletedProcess(a, 0, json.dumps({'42': info}), ''))
    def fake_transfer(args, **kwargs):
        calls.append(args)
        control = folder / 'remote/control'
        control.mkdir()
        (control / 'untrusted-link').symlink_to(tmp_path / 'outputs', target_is_directory=True)
        return subprocess.CompletedProcess(args, 0, '', '')
    monkeypatch.setattr(transport, 'command', fake_transfer)
    with pytest.raises(ValueError, match='Retrieval tree cannot contain symlinks'):
        transport.status(run, retrieve=True)
    assert len(calls) == 1
    assert not (tmp_path / 'outputs').exists()


def test_ledger_quota_is_rechecked_before_nancy_transfer(tmp_path, monkeypatch):
    import hashlib
    monkeypatch.setattr(transport, 'ROOT', tmp_path)
    monkeypatch.setattr(transport, 'ITEMS', ['source.txt'])
    (tmp_path / 'source.txt').write_text('science')
    config = tmp_path / 'pilot.json'
    config.write_text(json.dumps({'stage': 'pilot'}))
    digest = hashlib.sha256(b'science').hexdigest()
    monkeypatch.setitem(sys.modules, 'run_prospective_campaign',
                        types.SimpleNamespace(sources=lambda: {'source.txt': digest}))
    monkeypatch.setattr(transport, 'quota', lambda *a: {'available_bytes_personal': 99999999999})
    calls = []
    def gate():
        calls.append(True)
        if len(calls) == 1:
            return {'available_bytes_personal': 99999999999}
        raise RuntimeError('Rennes quota changed')
    monkeypatch.setattr(transport, 'ledger_quota', gate)
    monkeypatch.setattr(transport, 'ssh', lambda *a, **k: pytest.fail('must not transfer'))
    monkeypatch.setattr(transport, 'command', lambda *a, **k: pytest.fail('must not transfer'))
    with pytest.raises(RuntimeError, match='quota changed'):
        transport.launch('pilot-recheck-01', config_path=config)
    assert len(calls) == 2
    assert (tmp_path / 'experiments/prospective_grid5000/pilot-recheck-01/state.json').exists()
    assert not (tmp_path / 'outputs').exists()


def test_final_requires_completed_matching_pilot_before_upload(tmp_path, monkeypatch):
    config = tmp_path / 'final.json'
    pilot = tmp_path / 'manifest.json'
    config.write_text(json.dumps({'stage': 'final', 'scene_seeds': [1], 'pilot_manifest_sha256': 'wrong'}))
    pilot.write_text(json.dumps({'status': 'complete', 'config': {'stage': 'pilot'}}))
    monkeypatch.setattr(transport, 'ROOT', tmp_path)
    monkeypatch.setattr(transport, 'ledger_quota', lambda: {'available_bytes_personal': 99999999999})
    with pytest.raises(ValueError, match='differs'):
        transport.launch('final-check-01', stage='final', config_path=config, pilot_manifest=pilot)
    assert not (tmp_path / 'outputs').exists()


def test_final_launches_in_one_workspace_cannot_overlap(tmp_path, monkeypatch):
    monkeypatch.setattr(transport, 'ROOT', tmp_path)
    monkeypatch.setattr(transport, 'ledger_quota', lambda: {'available_bytes_personal': 99999999999})
    calls = []
    def inner(*args, **kwargs):
        calls.append(args[0])
        with pytest.raises(RuntimeError, match='local workspace lock'):
            transport.launch('final-shard-02', stage='final')
        return 'first finished'
    monkeypatch.setattr(transport, '_launch', inner)
    assert transport.launch('final-shard-01', stage='final') == 'first finished'
    assert calls == ['final-shard-01']
    assert not (tmp_path / 'outputs').exists()


def test_final_workspace_lock_cannot_be_a_symlink(tmp_path, monkeypatch):
    monkeypatch.setattr(transport, 'ROOT', tmp_path)
    monkeypatch.setattr(transport, 'ledger_quota', lambda: {'available_bytes_personal': 99999999999})
    runs = tmp_path / 'experiments/prospective_grid5000'
    runs.mkdir(parents=True)
    target = tmp_path / 'protected'
    target.write_text('unchanged')
    (runs / '.final-controller.lock').symlink_to(target)
    with pytest.raises(OSError):
        transport.launch('final-shard-01', stage='final')
    assert target.read_text() == 'unchanged'


def test_final_snapshot_contains_sealed_inputs_and_reserves_final_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(transport, 'ROOT', tmp_path)
    monkeypatch.setattr(transport, 'ITEMS', ['source.txt'])
    (tmp_path / 'source.txt').write_text('science')
    pilot_dir = tmp_path / 'pilot'
    pilot_dir = pilot_dir / 'output'
    pilot_dir.mkdir(parents=True)
    (pilot_dir.parent / 'control').mkdir()
    (pilot_dir.parent / 'control/node.json').write_text(json.dumps({'python': '3.12.12',
        'versions': {p: '1' for p in ('jax', 'jaxlib', 'flax', 'numpy', 'scipy', 'jaxmarl')}}))
    pilot = pilot_dir / 'manifest.json'
    profile = {'contexts': ['a']}
    pilot.write_text(json.dumps({'status': 'complete', 'elapsed_seconds': 5,
        'config': {'stage': 'pilot', 'scene_seeds': [1, 2],
                   'controlled': {'count': 2}, 'jaxnav': profile, 'brasier': profile}}))
    config = tmp_path / 'final.json'
    config.write_text(json.dumps({'stage': 'final', 'scene_seeds': [3, 4],
        'controlled': {'count': 2}, 'jaxnav': profile, 'brasier': profile,
        'pilot_manifest_sha256': transport.digest(pilot), 'final_source_sha256': {'a': 'b'}}))
    import hashlib
    expected_source = hashlib.sha256(b'science').hexdigest()
    cfg = json.loads(config.read_text())
    cfg['final_source_sha256'] = {'source.txt': expected_source}
    config.write_text(json.dumps(cfg))
    monkeypatch.setitem(sys.modules, 'run_prospective_campaign', types.SimpleNamespace(sources=lambda: {'source.txt': expected_source}))
    monkeypatch.setattr(transport, 'quota', lambda *a: {'available_bytes_personal': 99999999999})
    monkeypatch.setattr(transport, 'ledger_quota', lambda: {'available_bytes_personal': 99999999999})
    monkeypatch.setattr(transport, 'remaining_final_budget', lambda: 384)
    calls = []
    monkeypatch.setattr(transport, 'command', lambda args, **kw: subprocess.CompletedProcess(args, 0, '', ''))
    monkeypatch.setattr(transport, 'ledger', lambda *a, **kw: calls.append(kw) or {'ok': True})

    def fake_ssh(host, remote, check=True):
        if remote.startswith('sha256sum '):
            archive = tmp_path / 'experiments/prospective_grid5000/final-check-02/snapshot.tar.gz'
            return subprocess.CompletedProcess([], 0, transport.digest(archive) + '  snapshot\n', '')
        if remote.startswith('oarsub '):
            calls.append(remote)
            return subprocess.CompletedProcess([], 0, 'OAR_JOB_ID=42\n', '')
        return subprocess.CompletedProcess([], 0, '', '')

    monkeypatch.setattr(transport, 'ssh', fake_ssh)
    transport.launch('final-check-02', stage='final', config_path=config, pilot_manifest=pilot, wall_seconds=600)
    archive = tmp_path / 'experiments/prospective_grid5000/final-check-02/snapshot.tar.gz'
    with tarfile.open(archive) as tar:
        assert tar.extractfile('inputs/final_config.json').read() == config.read_bytes()
        assert tar.extractfile('inputs/pilot_manifest.json').read() == pilot.read_bytes()
    assert calls[0]['stage'] == 'final' and calls[0]['seconds'] == 600
    assert 'inputs/final_config.json inputs/pilot_manifest.json' in calls[1]
    assert not (tmp_path / 'outputs').exists()
    with pytest.raises(ValueError, match='already registered'):
        transport.launch('final-check-03', stage='final', config_path=config,
                         pilot_manifest=pilot, wall_seconds=600)


def test_retrieval_verifier_detects_tampered_brasier_bank(tmp_path):
    import hashlib
    output = tmp_path / 'remote/output'
    jax = output / 'jaxnav/a'
    brasier = output / 'brasier/b'
    seal = output / 'jaxnav_raw/a'
    for folder in (jax, brasier, seal):
        folder.mkdir(parents=True)
    one, two = {'id': 1}, {'id': 2}
    (jax / 'result.json').write_text(json.dumps(one))
    (brasier / 'result.json').write_text(json.dumps(two))
    (output / 'results.json').write_text(json.dumps([one, two]))
    (brasier / 'raw_banks.npz').write_bytes(b'bank')
    (brasier / 'scene.json').write_text(json.dumps({'metadata': {
        'raw_banks_sha256': hashlib.sha256(b'bank').hexdigest()}}))
    (seal / 'trace').write_bytes(b'trace')
    (seal / 'COMPLETED.json').write_text(json.dumps({'files': {
        'trace': hashlib.sha256(b'trace').hexdigest()}}))
    source = tmp_path / 'source'
    config = tmp_path / 'config'
    source.write_bytes(b'science')
    config.write_bytes(b'configuration')
    with tarfile.open(tmp_path / 'snapshot.tar.gz', 'w:gz') as tar:
        tar.add(source, arcname='source')
        tar.add(config, arcname='inputs/pilot_config.json')
    (output / 'manifest.json').write_text(json.dumps({'status': 'complete',
        'source_sha256': {'source': transport.digest(source)}, 'config_sha256': transport.digest(config)}))
    assert transport.verify_retrieved(tmp_path, {'stage': 'pilot'})['status'] == 'verified'
    (brasier / 'raw_banks.npz').write_bytes(b'altered')
    with pytest.raises(ValueError, match='checksum mismatch'):
        transport.verify_retrieved(tmp_path, {'stage': 'pilot'})

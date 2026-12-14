import hashlib
import io
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

import pytest

from scripts import retrospective_brasier_grid5000 as controller


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def fixture_capsule(tmp_path):
    folder = tmp_path / 'capsule'
    folder.mkdir()
    contents = {'inputs/archived_config.json': b'{}'}
    for name in controller.LEDGER_SOURCE_FILES:
        contents[name] = ('# ' + name).encode()
    with tarfile.open(folder / 'snapshot.tar.gz', 'w:gz') as archive:
        for name, data in contents.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    units = []
    for index in range(344):
        units.append({'scene': {'domain': 'brasier', 'context': 'forecast_day',
                     'scene_seed': index, 'metadata': {'access': 'full', 'budget': 704}, 'targets': [0, 1]},
                      'original_decision_budget': 704, 'original_cora_selected_index': 0,
                      'provenance': {'scene_path': '/original/scene.json', 'scene_sha256': 'fake'}})
    capsule = {'format': 'cora-retrospective-brasier-capsule-v1', 'shard_count': 32,
               'methods': ['q_learning', 'ppo', 'conservative_linear'], 'units': units,
               'snapshot_sha256': controller.digest(folder / 'snapshot.tar.gz'),
               'snapshot_files_sha256': {name: digest_bytes(data) for name, data in contents.items()},
               'config_sha256': digest_bytes(contents['inputs/archived_config.json']), 'run_seed': 20261212,
               'planning_estimate': {'limitations': 'test'}}
    (folder / 'capsule.json').write_text(json.dumps(capsule))
    return folder, controller.digest(folder / 'capsule.json')


def prepared(tmp_path):
    folder, sha = fixture_capsule(tmp_path)
    state_dir = tmp_path / 'controller'
    state = controller.prepare(folder, sha, 'test-run', state_dir)
    return state_dir, state


def test_dry_run_and_confirmations_never_use_network(tmp_path, monkeypatch):
    folder, sha = fixture_capsule(tmp_path)
    def forbidden(*args, **kwargs):
        raise AssertionError('No network is allowed')
    monkeypatch.setattr(controller, 'ssh', forbidden)
    plan = controller.dry_run(folder, sha, 'test-run')
    assert plan['reserved_core_hours'] == 128 and plan['cores_per_shard'] == 1
    assert plan['wall_seconds_per_shard'] == 14400 and plan['shards'] == 32
    directory = tmp_path / 'controller'
    controller.prepare(folder, sha, 'test-run', directory)
    for action in (controller.bootstrap, controller.stage, controller.submit):
        with pytest.raises(ValueError, match='explicit --confirm'):
            action(directory)
    assert controller.read(directory / 'state.json')['status'] == 'prepared'


def test_bootstrap_refuses_soft_quota_before_transfer(tmp_path, monkeypatch):
    directory, _ = prepared(tmp_path)
    calls = []
    def no_quota(host, **kwargs):
        calls.append(host)
        raise RuntimeError('Soft quota is exceeded')
    monkeypatch.setattr(controller, 'quota', no_quota)
    monkeypatch.setattr(controller, 'ssh', lambda *args, **kwargs: pytest.fail('must fail before remote writes'))
    monkeypatch.setattr(controller, 'rsync', lambda *args, **kwargs: pytest.fail('must not transfer'))
    with pytest.raises(RuntimeError, match='Soft quota'):
        controller.bootstrap(directory, confirm=True)
    assert calls == [controller.RENNES]
    state = controller.read(directory / 'state.json')
    assert state['bootstrap_status'] == 'not_started' and state['status'] == 'prepared'


def test_bootstrap_builds_sealed_venv_with_one_authoritative_ledger(tmp_path, monkeypatch):
    directory, state = prepared(tmp_path)
    binary = b'test-python312'
    binary_hash = digest_bytes(binary)
    monkeypatch.setattr(controller, 'RUNTIME_PYTHON_SHA', binary_hash)
    monkeypatch.setattr(controller, 'quota', lambda *args, **kwargs: {'remaining_bytes': 9999999999, 'remaining_inodes': 99999})
    calls = []
    def fake_download(path):
        with tarfile.open(path, 'w:gz') as archive:
            for name, data in ((controller.RUNTIME_NAME + '/bin/python3.12', binary),
                               (controller.RUNTIME_NAME + '/lib/test', b'library')):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
    def fake_ssh(host, remote, check=True):
        calls.append((host, remote))
        if 'sha256sum' in remote and controller.NANCY_RUNTIME in remote:
            return SimpleNamespace(returncode=0, stdout=binary_hash + '  binary\n', stderr='')
        if 'sha256sum' in remote and 'runtime.tar.gz' in remote:
            return SimpleNamespace(returncode=0, stdout=controller.digest(directory / 'rennes-runtime.tar.gz') + '  runtime\n', stderr='')
        return SimpleNamespace(returncode=0, stdout='', stderr='')
    monkeypatch.setattr(controller, '_download_runtime', fake_download)
    monkeypatch.setattr(controller, 'ssh', fake_ssh)
    monkeypatch.setattr(controller, 'rsync', lambda a, b: calls.append(('rsync', str(a), str(b))))
    monkeypatch.setattr(controller, 'verify_rennes_environment', lambda state: {'version': 'Python 3.12.12'})
    result = controller.bootstrap(directory, confirm=True)
    assert result['bootstrap_status'] == 'complete'
    assert len(result['ledger_source_sha256']) == 4
    assert (directory / 'rennes-pyvenv.cfg').read_text().find('version = 3.12.12') >= 0
    assert any('ln -s' in str(row) and '/.venv/bin/python' in str(row) for row in calls)
    assert all('oarsub' not in str(row) for row in calls)
    with pytest.raises(ValueError, match='already attempted'):
        controller.bootstrap(directory, confirm=True)


def test_runtime_manifest_rejects_escape_symlinks(tmp_path, monkeypatch):
    path = tmp_path / 'runtime.tar.gz'
    binary = b'python'
    monkeypatch.setattr(controller, 'RUNTIME_PYTHON_SHA', digest_bytes(binary))
    with tarfile.open(path, 'w:gz') as archive:
        info = tarfile.TarInfo(controller.RUNTIME_NAME + '/bin/python3.12')
        info.size = len(binary)
        archive.addfile(info, io.BytesIO(binary))
        link = tarfile.TarInfo(controller.RUNTIME_NAME + '/bin/escape')
        link.type = tarfile.SYMTYPE
        link.linkname = '../../../etc/passwd'
        archive.addfile(link)
    with pytest.raises(ValueError, match='escapes'):
        controller._runtime_manifest(path)


def test_stage_fails_closed_before_remote_write_when_environment_unavailable(tmp_path, monkeypatch):
    directory, _ = prepared(tmp_path)
    monkeypatch.setattr(controller, 'verify_rennes_environment', lambda _: (_ for _ in ()).throw(RuntimeError('bootstrap required')))
    monkeypatch.setattr(controller, 'ssh', lambda *args, **kwargs: pytest.fail('must not mutate remote'))
    monkeypatch.setattr(controller, 'rsync', lambda *args, **kwargs: pytest.fail('must not transfer'))
    with pytest.raises(RuntimeError, match='bootstrap required'):
        controller.stage(directory, confirm=True)
    assert controller.read(directory / 'state.json')['status'] == 'prepared'


def test_stage_failure_is_recorded_and_cannot_be_retried(tmp_path, monkeypatch):
    directory, _ = prepared(tmp_path)
    monkeypatch.setattr(controller, 'verify_rennes_environment', lambda _: {'version': 'Python 3.12.12'})
    monkeypatch.setattr(controller, 'quota', lambda *args, **kwargs: {'remaining_bytes': 9_000_000_000, 'remaining_inodes': 99999})
    monkeypatch.setattr(controller, '_check_budget', lambda: 200.)
    monkeypatch.setattr(controller, 'ssh', lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout='', stderr=''))
    monkeypatch.setattr(controller, 'rsync', lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError('transfer interrupted')))
    with pytest.raises(RuntimeError, match='transfer interrupted'):
        controller.stage(directory, confirm=True)
    assert controller.read(directory / 'state.json')['status'] == 'staging_incomplete'
    with pytest.raises(ValueError, match='already attempted'):
        controller.stage(directory, confirm=True)


def test_ledger_action_uses_rennes_venv_one_core_and_original_ledger(tmp_path, monkeypatch):
    _, state = prepared(tmp_path)
    state.update(bootstrap_status='complete', ledger_source_sha256={'cora/constrained/budget.py': 'abc'})
    calls = []
    def fake_ssh(host, remote, **kwargs):
        calls.append((host, remote))
        return SimpleNamespace(stdout=json.dumps({'cores': 1, 'stage': 'final', 'reserved_core_hours': 4.}), returncode=0)
    monkeypatch.setattr(controller, 'ssh', fake_ssh)
    receipt = controller.ledger_action(state, 'reserve', 'job-1', shard=7)
    assert receipt['cores'] == 1 and calls[0][0] == controller.RENNES
    assert '/.venv/bin/python' in calls[0][1] and 'cores=1,seconds=14400' in calls[0][1]
    assert controller.RENNES_LEDGER in calls[0][1]


def test_ambiguous_submission_reserves_once_and_never_resubmits(tmp_path, monkeypatch):
    directory, state = prepared(tmp_path)
    state['status'] = 'staged'
    controller.atomic(directory / 'state.json', state)
    monkeypatch.setattr(controller, 'verify_rennes_environment', lambda _: {'version': 'Python 3.12.12'})
    monkeypatch.setattr(controller, 'quota', lambda *args, **kwargs: {'remaining_bytes': 9_000_000_000, 'remaining_inodes': 99999})
    monkeypatch.setattr(controller, '_check_budget', lambda: 200.)
    monkeypatch.setattr(controller, '_remote_artifacts', lambda _: None)
    reservations = []
    def fake_ledger(state, action, identifier, **kwargs):
        reservations.append((action, identifier))
        return {'cores': 1, 'stage': 'final', 'reserved_core_hours': 4.}
    monkeypatch.setattr(controller, 'ledger_action', fake_ledger)
    calls = []
    def fake_ssh(host, remote, **kwargs):
        calls.append(remote)
        return SimpleNamespace(returncode=0, stdout='OAR_JOB_ID=123\n' if len(calls) == 1 else 'unexpected output', stderr='')
    monkeypatch.setattr(controller, 'ssh', fake_ssh)
    with pytest.raises(RuntimeError, match='ambiguous'):
        controller.submit(directory, confirm=True)
    saved = controller.read(directory / 'state.json')
    assert saved['status'] == 'submission_incomplete'
    assert saved['jobs'][0]['status'] == 'submitted' and saved['jobs'][0]['job_id'] == 123
    assert saved['jobs'][1]['status'] == 'submission_ambiguous'
    assert len(reservations) == 2 and len(calls) == 2
    with pytest.raises(ValueError, match='already attempted'):
        controller.submit(directory, confirm=True)
    assert len(reservations) == 2 and len(calls) == 2


def test_retrieve_keeps_logs_when_ledger_settlement_fails(tmp_path, monkeypatch):
    directory, state = prepared(tmp_path)
    state['status'] = 'submitted'
    state['jobs'][0].update(status='submitted', job_id=456)
    controller.atomic(directory / 'state.json', state)
    monkeypatch.setattr(controller, 'scheduler_status', lambda _: {
        'state': 'Terminated', 'start_time': 10, 'stop_time': 20, 'exit_code': 0})
    monkeypatch.setattr(controller, 'verify_rennes_environment',
                        lambda _: (_ for _ in ()).throw(RuntimeError('ledger unavailable')))
    monkeypatch.setattr(controller, 'ledger_action', lambda *args, **kwargs: pytest.fail('must not settle'))
    monkeypatch.setattr(controller, 'ssh', lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout='', stderr=''))
    def fake_rsync(source, destination):
        path = Path(destination)
        if str(source).endswith('/'):
            (path / 'partial.txt').write_text('kept')
        else:
            path.write_text('scheduler log')
    monkeypatch.setattr(controller, 'rsync', fake_rsync)
    result = controller.retrieve(directory, 0)
    assert result['status'] == 'retrieved_needs_reconciliation'
    assert 'ledger unavailable' in result['ledger_settlement_error']
    assert (directory / 'retrieved/0/output/partial.txt').read_text() == 'kept'
    assert (directory / 'retrieved/0/oar.stdout').read_text() == 'scheduler log'
    with pytest.raises(ValueError, match='unretrieved'):
        controller.retrieve(directory, 0)


def test_complete_shard_is_verified_and_settled_using_one_core(tmp_path, monkeypatch):
    directory, state = prepared(tmp_path)
    state['status'] = 'submitted'
    state['jobs'][0].update(status='submitted', job_id=456)
    controller.atomic(directory / 'state.json', state)
    capsule = controller.read(Path(state['capsule_dir']) / 'capsule.json')
    monkeypatch.setattr(controller, 'scheduler_status', lambda _: {
        'state': 'Terminated', 'start_time': 10, 'stop_time': 3610, 'exit_code': 0})
    monkeypatch.setattr(controller, 'verify_rennes_environment', lambda _: {'version': 'Python 3.12.12'})
    monkeypatch.setattr(controller, 'quota', lambda *args, **kwargs: {})
    settlements = []
    def finish(state, action, identifier, **kwargs):
        settlements.append((action, kwargs['elapsed']))
        return {'cores': 1, 'state': 'completed', 'actual_core_hours': 1.}
    monkeypatch.setattr(controller, 'ledger_action', finish)
    monkeypatch.setattr(controller, 'ssh', lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout='', stderr=''))
    def fake_rsync(source, destination):
        path = Path(destination)
        if not str(source).endswith('/'):
            path.write_text('scheduler log')
            return
        controls = []
        for original in capsule['units'][0::32]:
            scene = original['scene']
            unit = {'format': 'cora-retrospective-brasier-unit-v1', 'context': scene['context'],
                    'scene_seed': scene['scene_seed'], 'access': scene['metadata']['access'],
                    'original_cora_selected_index': original['original_cora_selected_index'],
                    'original_decision_budget': 704, 'new_decision_budget': 704, 'equal_decision_budget': True,
                    'provenance': original['provenance'], 'run_seed': capsule['run_seed'],
                    'records': [{'method': name, 'status': 'ok'} for name in ('q_learning', 'ppo', 'conservative_linear')]}
            filename = f"unit-{scene['scene_seed']}.json"
            file = path / filename
            file.write_text(json.dumps(unit))
            controls.append({'file': filename, 'sha256': controller.digest(file), 'failed_methods': []})
        control = {'format': 'cora-retrospective-brasier-shard-v1', 'capsule_sha256': state['capsule_sha256'],
                   'snapshot_sha256': state['snapshot_sha256'], 'shard_index': 0, 'shard_count': 32,
                   'status': 'complete', 'units': controls}
        (path / 'control.json').write_text(json.dumps(control))
    monkeypatch.setattr(controller, 'rsync', fake_rsync)
    result = controller.retrieve(directory, 0)
    assert result['status'] == 'retrieved' and result['retrieval_verification']['units'] == 11
    assert settlements == [('finish', 3600.)]
    assert result['ledger_settlement']['actual_core_hours'] == 1.

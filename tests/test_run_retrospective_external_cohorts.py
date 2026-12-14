import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import run_retrospective_external_cohorts as launcher


def spec():
    return {'format': 'test', 'master_seed': 123, 'jaxnav_seeds': [1, 2],
            'brasier_units': [{'context': 'forecast_day', 'seed': 5}],
            'methods': list(launcher.METHODS), 'source_sha256': {}, 'brasier_caveat': 'reconstructed'}


def mock_run(command, **kwargs):
    assert kwargs['timeout'] is None
    assert kwargs['env']['OMP_NUM_THREADS'] == '1'
    assert kwargs['env']['OPENBLAS_NUM_THREADS'] == '1'
    args = list(map(str, command))
    output = Path(args[args.index('--output') + 1])
    if '--verify-existing' in args:
        assert output.exists()
    elif args[1].endswith('run_retrospective_jaxnav_external.py'):
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text('{}')
        output.with_name(output.name + '.state.json').write_text('{}')
    elif args[1].endswith('run_retrospective_brasier_external.py'):
        output.mkdir(parents=True)
        (output / 'manifest.json').write_text('{}')
    else:
        output.write_text('{"format":"test-analysis"}')
    kwargs['stdout'].write('test stdout\n')
    kwargs['stderr'].write('test stderr\n')
    return SimpleNamespace(returncode=0)


def test_dry_run_does_not_create_output(tmp_path, monkeypatch, capsys):
    output = tmp_path / 'planned'
    monkeypatch.setattr(launcher, 'prepare', lambda **kw: spec())
    monkeypatch.setattr(sys, 'argv', ['launcher', '--output', str(output)])
    launcher.main()
    info = json.loads(capsys.readouterr().out)
    assert info['mode'] == 'dry-run; no files written'
    assert info['jaxnav_scenes'] == 2 and info['brasier_territories'] == 1
    assert not output.exists()


def test_sequential_execute_records_commands_and_preserves_existing_analysis(tmp_path, monkeypatch):
    output = tmp_path / 'run'
    monkeypatch.setattr(launcher, '_check_merged', lambda *args: None)
    monkeypatch.setattr(launcher, '_check_brasier', lambda *args: 'hash')
    result = launcher.execute(output, spec(), run=mock_run)
    assert result['status'] == 'complete'
    events = launcher._events(output / 'actions.jsonl')
    assert [row['label'] for row in events if row['event'] == 'started'] == [
        'jaxnav-run-1', 'jaxnav-run-2', 'jaxnav-merge', 'brasier-run', 'external-analysis']
    assert len(list((output / 'logs').glob('*.stdout.log'))) == 5
    assert len(list((output / 'logs').glob('*.stderr.log'))) == 5
    assert not (output / 'launcher.lock').exists()
    # Resume verifies the two completed units; it never replaces the existing analysis.
    with pytest.raises(ValueError, match='Analysis output already exists'):
        launcher.execute(output, spec(), run=mock_run)
    events = launcher._events(output / 'actions.jsonl')
    assert [row['label'] for row in events if row['event'] == 'started'][-2:] == [
        'jaxnav-verify-1', 'jaxnav-verify-2']


def test_failure_is_recorded_and_never_automatically_retried(tmp_path):
    output = tmp_path / 'run'
    calls = []
    def failure(command, **kwargs):
        calls.append(command)
        kwargs['stderr'].write('failure details')
        return SimpleNamespace(returncode=7)
    with pytest.raises(RuntimeError, match='failed'):
        launcher.execute(output, spec(), run=failure)
    assert len(calls) == 1
    with pytest.raises(ValueError, match='unfinished or failed'):
        launcher.execute(output, spec(), run=failure)
    assert len(calls) == 1
    assert 'failure details' in next((output / 'logs').glob('*.stderr.log')).read_text()


def test_interruption_leaves_ambiguous_marker_and_blocks_retry(tmp_path):
    output = tmp_path / 'run'
    def interrupted(command, **kwargs):
        raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        launcher.execute(output, spec(), run=interrupted)
    with pytest.raises(ValueError, match='unfinished or failed'):
        launcher.execute(output, spec(), run=mock_run)


def test_explicit_timeout_is_recorded_and_blocks_retry(tmp_path):
    output = tmp_path / 'run'
    def timeout(command, **kwargs):
        assert kwargs['timeout'] == 1.5
        raise subprocess.TimeoutExpired(command, kwargs['timeout'])
    with pytest.raises(RuntimeError, match='hard timeout'):
        launcher.execute(output, spec(), hard_timeout=1.5, run=timeout)
    events = [json.loads(line) for line in (output / 'actions.jsonl').read_text().splitlines()]
    assert events[-1]['status'] == 'explicit_hard_timeout'
    with pytest.raises(ValueError, match='unfinished or failed'):
        launcher.execute(output, spec(), run=mock_run)


def test_settings_change_and_unowned_directory_are_rejected(tmp_path):
    output = tmp_path / 'occupied'
    output.mkdir()
    (output / 'unrelated.txt').write_text('keep')
    with pytest.raises(ValueError, match='nonempty'):
        launcher.execute(output, spec(), run=mock_run)
    assert (output / 'unrelated.txt').read_text() == 'keep'
    output2 = tmp_path / 'settings'
    output2.mkdir()
    (output2 / 'settings.json').write_text('{}')
    with pytest.raises(ValueError, match='settings or sources'):
        launcher.execute(output2, spec(), run=mock_run)

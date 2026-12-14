import hashlib
import json
from pathlib import Path
import sys

import pytest

from scripts import run_retrospective_jaxnav_external as driver


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + '\n')
    return digest(path)


def archive(tmp_path):
    workspace = tmp_path / 'workspace'
    campaign = workspace / 'outputs/campaign'
    cfg = workspace / 'configs'
    refs = [0., .5, 1.]
    states = [[0, 0], [0, 1], [1, 0]]
    base_plan = {'states': states, 'features': [[1., 0.], [1., 1.], [1., 2.]],
                 'targets': [0, 1, 2], 'baseline': 0}
    protocol = {'plans': {'jaxnav/isolated/restricted': {**base_plan, 'accessible': [0, 1]},
                          'jaxnav/isolated/full': {**base_plan, 'accessible': [0, 1, 2]}}}
    proto_path = cfg / 'protocol.json'
    proto_hash = write_json(proto_path, protocol)
    spec = {'cohort': {'scenes_per_context_target': 1, 'contexts': ['isolated']},
            'restricted_budget_12': {'budget': 12}, 'full_budget_100': {'budget': 100}}
    spec_path = cfg / 'spec.json'
    spec_hash = write_json(spec_path, spec)
    seal = {'format': 'cora-external-baseline-jaxnav-v1', 'protocol': 'configs/protocol.json',
            'protocol_sha256': proto_hash, 'comparison_spec': 'configs/spec.json',
            'comparison_spec_sha256': spec_hash, 'assessment_seeds': [42]}
    seal_path = cfg / 'seal.json'
    seal_hash = write_json(seal_path, seal)
    snapshot = campaign / 'snapshot.tar.gz'
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(b'fake sealed archive for testing')
    write_json(campaign / 'state.json', {'stage': 'complete', 'snapshot_sha256': digest(snapshot),
              'seal': 'configs/seal.json', 'seal_sha256': seal_hash,
              'protocol_sha256': proto_hash, 'seeds': [42]})
    unit = campaign / 'retrieved/0/units/jaxnav-42'
    data = {'isolated': {'reference': refs, 'views': {'restricted': {'decision': {'selection': {'conditioned': 1}}}}}}
    result_hash = write_json(unit / 'results.json', data)
    write_json(unit / 'manifest.json', {'files': {'results.json': result_hash}})
    write_json(unit / 'status.json', {'seed': 42, 'domain': 'jaxnav', 'status': 'complete',
               'seal_sha256': seal_hash, 'protocol_sha256': proto_hash,
               'source_integrity_after_execution': 'verified'})
    records = {}
    for access, budget in driver.GROUPS:
        queries = [{'index': i % 2, 'step': i, 'value': refs[i % 2]} for i in range(budget)]
        records[f'isolated/{access}_{budget}'] = [{'seed': 42, 'methods': {'cora': {
            'selected': 1, 'gain': .49, 'regret': .50, 'queries': queries}}}]
    analysis_hash = write_json(campaign / 'external-analysis.json', {'seal_sha256': seal_hash, 'failures': [], 'records': records})
    write_json(campaign / 'audit.json', {'status': 'passed', 'seal_sha256': seal_hash, 'unit_count': 1})
    write_json(campaign / 'external-analysis-audit.json', {'status': 'passed', 'seal_sha256': seal_hash,
               'analysis_sha256': analysis_hash, 'scene_count': 1})
    return workspace, campaign, unit


def test_frozen_cora_selections_and_exact_budgets_are_preserved(tmp_path):
    workspace, campaign, _ = archive(tmp_path)
    result = driver.replay(campaign, workspace)
    assert result['source']['original_cora_recomputed'] is False
    assert len(result['records']) == 9
    for row in result['records']:
        assert row['cora_selected'] == 1 and row['scene_seed'] == 42
        assert not row['cora_adoption_authorized']
        assert row['evaluation']['cora_regret'] == pytest.approx(.5)
        assert row['selector']['status'] == 'ok'
        assert len(row['selector']['queries']) == row['historical_budget']
        assert row['source_kind'] == 'external_jaxnav_unit'
        allowed = [0, 1] if row['access'] == 'restricted' else [0, 1, 2]
        assert all(q['index'] in allowed for q in row['selector']['queries'])


def test_scene_seed_filter_uses_only_a_sealed_scene(tmp_path):
    workspace, campaign, _ = archive(tmp_path)
    output = driver.replay(campaign, workspace, scene_seed_filter=42)
    assert output['source']['scene_seed_filter'] == 42
    assert len(output['records']) == 9
    assert {row['scene_seed'] for row in output['records']} == {42}
    with pytest.raises(ValueError, match='absent from the sealed cohort'):
        driver.replay(campaign, workspace, scene_seed_filter=43)


def test_single_unit_checkpoint_and_explicit_replay_verification(tmp_path, monkeypatch, capsys):
    workspace, campaign, unit = archive(tmp_path)
    output = tmp_path / 'new-run/unit-42.json'
    args = ['run_retrospective_jaxnav_external.py', '--campaign', str(campaign),
            '--workspace', str(workspace), '--scene-seed', '42', '--output', str(output)]
    monkeypatch.setattr(sys, 'argv', args)
    driver.main()
    state_path = output.with_name(output.name + '.state.json')
    state = json.loads(state_path.read_text())
    assert state['status'] == 'complete' and state['scene_seed'] == 42
    assert state['output_sha256'] == digest(output) and state['records'] == 9
    assert not output.with_name(output.name + '.partial').exists()
    monkeypatch.setattr(sys, 'argv', args + ['--verify-existing'])
    driver.main()
    assert json.loads(capsys.readouterr().out.splitlines()[-1])['status'] == 'verified'
    monkeypatch.setattr(sys, 'argv', args)
    with pytest.raises(ValueError, match='no automatic retry'):
        driver.main()
    data = json.loads((unit / 'results.json').read_text())
    data['isolated']['reference'][2] = 900.
    write_json(unit / 'results.json', data)
    monkeypatch.setattr(sys, 'argv', args + ['--verify-existing'])
    with pytest.raises(ValueError, match='modified sealed artifact'):
        driver.main()


def test_failure_state_blocks_ambiguous_retry(tmp_path, monkeypatch):
    workspace, campaign, _ = archive(tmp_path)
    output = tmp_path / 'new-run/unit-42.json'
    args = ['run_retrospective_jaxnav_external.py', '--campaign', str(campaign),
            '--workspace', str(workspace), '--scene-seed', '42', '--output', str(output)]
    monkeypatch.setattr(sys, 'argv', args)
    def interrupted(*args, **kwargs):
        raise RuntimeError('simulated interruption')
    monkeypatch.setattr(driver, 'replay', interrupted)
    with pytest.raises(RuntimeError, match='simulated interruption'):
        driver.main()
    state_path = output.with_name(output.name + '.state.json')
    state = json.loads(state_path.read_text())
    assert state['status'] == 'failed' and state['exception_type'] == 'RuntimeError'
    assert not output.exists()
    with pytest.raises(ValueError, match='no automatic retry'):
        driver.main()
    # A kill may leave a running marker; it is also never retried automatically.
    state['status'] = 'running'
    write_json(state_path, state)
    with pytest.raises(ValueError, match='no automatic retry'):
        driver.main()


def test_verify_rejects_modified_output_or_settings(tmp_path, monkeypatch):
    workspace, campaign, _ = archive(tmp_path)
    output = tmp_path / 'new-run/unit-42.json'
    args = ['run_retrospective_jaxnav_external.py', '--campaign', str(campaign),
            '--workspace', str(workspace), '--scene-seed', '42', '--output', str(output)]
    monkeypatch.setattr(sys, 'argv', args)
    driver.main()
    with pytest.raises(ValueError, match='different settings'):
        driver.verify_existing(output, campaign, workspace, master_seed=9, scene_seed=42)
    output.write_text(output.read_text() + ' ')
    with pytest.raises(ValueError, match='altered'):
        driver.verify_existing(output, campaign, workspace, master_seed=driver.DEFAULT_SEED, scene_seed=42)


def test_completed_units_are_verified_and_merged_for_existing_analyzer(tmp_path, monkeypatch):
    workspace, campaign, _ = archive(tmp_path)
    units = tmp_path / 'new-run/units'
    output = units / 'unit-42.json'
    args = ['run_retrospective_jaxnav_external.py', '--campaign', str(campaign),
            '--workspace', str(workspace), '--scene-seed', '42', '--output', str(output)]
    monkeypatch.setattr(sys, 'argv', args)
    driver.main()
    merged_output = tmp_path / 'new-run/merged.json'
    merge_args = ['run_retrospective_jaxnav_external.py', '--campaign', str(campaign),
                  '--workspace', str(workspace), '--merge-units-dir', str(units), '--output', str(merged_output)]
    monkeypatch.setattr(sys, 'argv', merge_args)
    driver.main()
    merged = json.loads(merged_output.read_text())
    assert merged['format'] == 'cora-retrospective-external-jaxnav-results-v1'
    assert merged['source']['scene_seed_filter'] is None
    assert merged['source']['merged_units'][0]['scene_seed'] == 42
    assert merged['source']['merged_units'][0]['output_sha256'] == digest(output)
    assert len(merged['records']) == 9
    assert {(r['context'], r['scene_seed'], r['access'], r['historical_budget'], r['method'])
            for r in merged['records']} == {
                ('isolated', 42, access, budget, method)
                for access, budget in driver.GROUPS for method in driver.METHODS}
    assert json.loads(merged_output.with_name(merged_output.name + '.state.json').read_text())['status'] == 'complete'


def test_merge_refuses_ambiguous_altered_and_duplicate_units(tmp_path, monkeypatch):
    workspace, campaign, _ = archive(tmp_path)
    units = tmp_path / 'new-run/units'
    output = units / 'unit-42.json'
    args = ['run_retrospective_jaxnav_external.py', '--campaign', str(campaign),
            '--workspace', str(workspace), '--scene-seed', '42', '--output', str(output)]
    monkeypatch.setattr(sys, 'argv', args)
    driver.main()
    state_path = output.with_name(output.name + '.state.json')
    original_state = json.loads(state_path.read_text())
    status = {**original_state, 'status': 'running'}
    write_json(state_path, status)
    with pytest.raises(ValueError, match='ambiguous'):
        driver.merge_units(units, campaign, workspace, master_seed=driver.DEFAULT_SEED)
    write_json(state_path, original_state)
    duplicate = units / 'unit-42-copy.json'
    duplicate.write_bytes(output.read_bytes())
    write_json(duplicate.with_name(duplicate.name + '.state.json'), original_state)
    with pytest.raises(ValueError, match='Duplicate or unexpected'):
        driver.merge_units(units, campaign, workspace, master_seed=driver.DEFAULT_SEED)
    duplicate.unlink()
    duplicate.with_name(duplicate.name + '.state.json').unlink()
    output.write_text(output.read_text() + ' ')
    with pytest.raises(ValueError, match='altered'):
        driver.merge_units(units, campaign, workspace, master_seed=driver.DEFAULT_SEED)


def test_tampering_with_audited_analysis_or_unit_is_rejected(tmp_path):
    workspace, campaign, unit = archive(tmp_path)
    path = campaign / 'external-analysis.json'
    path.write_text(path.read_text() + ' ')
    with pytest.raises(ValueError, match='modified sealed artifact'):
        driver.load_archive(campaign, workspace)
    workspace2, campaign2, unit2 = archive(tmp_path / 'second')
    data = json.loads((unit2 / 'results.json').read_text())
    data['isolated']['reference'][2] = 900.
    write_json(unit2 / 'results.json', data)
    with pytest.raises(ValueError, match='modified sealed artifact'):
        driver.load_archive(campaign2, workspace2)


def test_restricted_target_cannot_be_queried(tmp_path, monkeypatch):
    workspace, campaign, _ = archive(tmp_path)

    def bad_runner(name, public, observe, budgets, seed, config):
        assert not hasattr(public, 'reference_means')
        observe(2, 0)
        return [{'selected_index': 2, 'budget': budgets[0]}], []

    monkeypatch.setattr(driver, 'run_organization_rl', bad_runner)
    output = driver.replay(campaign, workspace)
    restricted = [r for r in output['records'] if r['access'] == 'restricted' and r['method'] != 'conservative_linear']
    assert len(restricted) == 2
    assert all(r['selector']['status'] == 'failed' and r['selector']['selected_index'] == 0 for r in restricted)
    assert all('not experimentally accessible' in r['selector']['message'] for r in restricted)


def test_protects_historical_campaign_directory(tmp_path, monkeypatch):
    _, campaign, _ = archive(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['run_retrospective_jaxnav_external.py', '--campaign', str(campaign),
                                     '--output', str(campaign / 'new.json')])
    with pytest.raises(ValueError, match='archived campaign'):
        driver.main()
    assert not (campaign / 'new.json').exists()

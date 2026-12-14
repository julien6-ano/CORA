import hashlib
import json
from pathlib import Path

import pytest

from scripts import audit_jaxnav_preparation_budget as audit


def test_nominal_ceiling_is_necessary_only_and_no_hidden_division():
    row = audit.ceiling(1600, 36, 12, 400, 16)
    assert row['known_cora_data_lower_bound'] == 6436
    assert row['ceiling_total'] == 6400
    assert row['deficit_against_known_minimum'] == 36
    assert row['status'] == 'excluded'
    row = audit.ceiling(1600, 36, 12, 400, 18)
    assert row['status'] == 'not_excluded'
    assert row['remaining_after_known_minimum'] == 764
    # Passing only this lower-bound check is not evidence that total cost fits.
    assert 'certified' not in row['status']


def test_threshold_accounts_for_design_and_rounds_up():
    assert audit.minimum_decisions(1600, 36, 12, 16) == 409
    assert audit.minimum_decisions(1600, 36, 12, 18) == 273
    assert audit.minimum_decisions(1600, 36, 12, 20) == 205
    assert audit.minimum_decisions(1600, 36, 12, 12) is None
    assert audit.minimum_decisions(0, 0, 12, 12) == 1
    assert audit.ceiling(1600, 36, 12, 272, 18)['status'] == 'excluded'
    assert audit.ceiling(1600, 36, 12, 273, 18)['status'] == 'not_excluded'


def test_invalid_counts_are_rejected():
    for value in (True, -1, 0.5):
        with pytest.raises(ValueError):
            audit.ceiling(1600, 36, 12, value, 16)
        with pytest.raises(ValueError):
            audit.minimum_decisions(1600, 36, 12, value)
    with pytest.raises(ValueError):
        audit.ceiling(1, 0, 0, 0, 0)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def synthetic_pilots(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, 'ROOT', tmp_path)
    monkeypatch.setattr(audit, 'PILOT', tmp_path / 'pilot')
    states = [[i] for i in range(20)]
    features = [[i, 1] for i in range(20)]
    accessible = list(range(18))
    plan = {'states': states, 'features': features, 'accessible': accessible,
            'targets': list(range(20)), 'baseline': 0, 'pilot_scene_seeds': [10, 11],
            'pilot_inputs': {}}
    manifest = {'artifacts_sha256': {}}
    for seed in plan['pilot_scene_seeds']:
        raw = audit.PILOT / 'jaxnav_raw' / 'isolated_2' / f'seed_{seed}'
        values = {'seed': seed, 'scene': 'isolated', 'role': 'pilot', 'states': states,
                  'values': list(range(20))}
        values_hash = write_json(raw / 'values.json', values)
        seal = {'format': 'cora-conditioned-native-v1', 'scene': 'isolated', 'seed': seed,
                'role': 'pilot', 'episodes': 20, 'files': {'values.json': values_hash}}
        seal_hash = write_json(raw / 'COMPLETED.json', seal)
        manifest['artifacts_sha256'][str((raw / 'COMPLETED.json').relative_to(audit.PILOT))] = seal_hash
        manifest['artifacts_sha256'][str((raw / 'values.json').relative_to(audit.PILOT))] = values_hash
        scene = {'scene_seed': seed, 'context': 'isolated', 'domain': 'jaxnav',
                 'states': states, 'features': features, 'accessible': accessible,
                 'targets': list(range(20)), 'baseline': 0,
                 'reference_means': values['values'], 'metadata': {'stage': 'pilot'}}
        path = audit.PILOT / 'jaxnav' / 'isolated' / str(seed) / 'restricted' / 'scene.json'
        digest = write_json(path, scene)
        plan['pilot_inputs'][str(path.relative_to(tmp_path))] = digest
        manifest['artifacts_sha256'][str(path.relative_to(audit.PILOT))] = digest
    return {'plans': {'jaxnav/isolated/restricted': plan}}, manifest


def test_design_inputs_and_total_pilot_bank_are_not_confused(tmp_path, monkeypatch):
    protocol, manifest = synthetic_pilots(tmp_path, monkeypatch)
    result = audit.assess_context('isolated', protocol, manifest, [12, 13], [14, 15])
    assert result['input_data_values_used_by_plan'] == 36
    assert result['all_pilot_organization_returns_recorded'] == 40
    assert [unit['accessible_values_read_by_plan'] for unit in result['units']] == [18, 18]
    with pytest.raises(ValueError, match='separation'):
        audit.assess_context('isolated', protocol, manifest, [10, 13], [14, 15])


def test_pilot_record_tampering_is_rejected(tmp_path, monkeypatch):
    protocol, manifest = synthetic_pilots(tmp_path, monkeypatch)
    raw = audit.PILOT / 'jaxnav_raw/isolated_2/seed_10/values.json'
    raw.write_text('{}')
    with pytest.raises(ValueError, match='modified artifact'):
        audit.assess_context('isolated', protocol, manifest, [12], [13])

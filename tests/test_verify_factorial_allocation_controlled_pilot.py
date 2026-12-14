import json

import pytest

from scripts import factorial_allocation_controlled_pilot as pilot
from scripts import verify_factorial_allocation_controlled_pilot as checker


def tiny_config():
    config = json.loads((pilot.ROOT/'configs/factorial_allocation_controlled_pilot_20261212_v1.json').read_text())
    config['settings'] = [
        {'groups': 2, 'star_samples_per_edit': [3, 6, 9]},
        {'groups': 3, 'star_samples_per_edit': [4, 8, 12]},
    ]
    config['trials_per_cell'] = 6
    config['bootstrap_resamples'] = 10
    config['assessment_seed'] = 23
    config['bootstrap_seed'] = 24
    return config


def test_independent_checker_rejects_modified_outcome_and_source(tmp_path, monkeypatch):
    config = tiny_config()
    monkeypatch.setattr(pilot, 'ROOT', tmp_path)
    config_path = tmp_path/'input.json'
    config_path.write_text(json.dumps(config))
    folder = tmp_path/'experiments'/'controlled'
    pilot.create_freeze(config_path, folder)
    pilot.run_frozen(folder)
    checked = checker.verify(folder)
    assert checked['status'] == 'passed'
    assert checked['cells'] == 24
    assert checked['independent_draws'] == 144
    assert checked['method_outcomes'] == 720
    started_path = folder/'run_started.json'
    original_started = started_path.read_text()
    started_path.write_text(json.dumps({'status': 'started', 'freeze_sha256': 'changed'}))
    with pytest.raises(ValueError, match='protocol'):
        checker.verify(folder)
    started_path.write_text(original_started)
    report_path = folder/'results.json'
    report = json.loads(report_path.read_text())
    report['cells'][0]['trials_data'][0]['methods']['point_uniform']['net_gain'] += .1
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='gain'):
        checker.verify(folder)
    (folder/'pilot.py').write_text('changed')
    with pytest.raises(ValueError, match='frozen source'):
        checker.verify(folder)

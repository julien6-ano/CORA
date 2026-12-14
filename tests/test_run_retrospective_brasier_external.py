import json
from pathlib import Path
import sys

import numpy as np
import pytest

from scripts import run_retrospective_brasier_external as replay


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def cohort_fixture(tmp_path):
    seeds = {'forecast_day': list(range(1, 41)), 'open_season': list(range(41, 81))}
    protocol_path = tmp_path / 'protocol.json'
    write(protocol_path, {'stage': 'sealed before new data', 'seeds': seeds})
    root = tmp_path / 'recovered'
    write(root / 'recovery_provenance.json', {
        'count': 80, 'protocol_sha256': replay.sha256(protocol_path),
        'unit_seeds': list(range(1, 81)),
    })
    original_path = tmp_path / 'original-results.json'
    original_rows = [{'context': context, 'seed': seed,
                      'views': {'all_36': {'methods': {'conditioned': {
                          'selected_index': 14, 'regret_reference_point': 0.}}}}}
                     for context, items in seeds.items() for seed in items]
    write(original_path, {'protocol_sha256': replay.sha256(protocol_path), 'scenes': original_rows})
    unit = root / 'units' / '1'
    unit.mkdir(parents=True)
    experiments = [14, 0, 1, 2, 3, 4, 5, 6, 18, 24, 30]
    bank_path = unit / 'banks.npz'
    observations = np.full((11, 2816), .4, dtype=np.float32)
    reference = np.full((36, 4096), .4, dtype=np.float32)
    np.savez_compressed(bank_path, observations_indices=np.array(experiments),
                        observations_normalized_return=observations,
                        reference_indices=np.arange(36), reference_normalized_return=reference)
    manifest = {
        'status': 'complete', 'domain': 'brasier', 'context': 'forecast_day', 'seed': 1,
        'protocol_sha256': replay.sha256(protocol_path), 'bank_sha256': replay.sha256(bank_path),
        'episode_keys': {'calibration': [0], 'observations': list(range(1, 2817)),
                         'reference': list(range(2817, 6913))},
        'experiments': experiments, 'baseline': 14, 'states': [[i, 0] for i in range(36)],
        'features': [[1., float(i == 14)] for i in range(36)], 'costs': [0.] * 36,
        'targets': list(range(36)), 'recovery': {'episode_keys_attestation': 'reconstructed'},
    }
    write(unit / 'manifest.json', manifest)
    return protocol_path, root, original_path, bank_path, unit / 'manifest.json'


def test_replays_with_guarded_decisions_then_loads_references(tmp_path, monkeypatch):
    proto, root, original, bank, manifest = cohort_fixture(tmp_path)
    cohort = replay.load_cohort(proto, root, original)
    before = replay.sha256(bank), replay.sha256(original)
    finished = []
    real_run = replay.run_selector
    real_load = replay.np.load
    def monitored_run(*args, **kwargs):
        result = real_run(*args, **kwargs)
        finished.append(result['status'])
        return result
    class Archive:
        def __init__(self, path, *args, **kwargs):
            self.archive = real_load(path, *args, **kwargs)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.archive.close()
        def __getitem__(self, key):
            if key.startswith('reference_'):
                assert len(finished) == 3
            return self.archive[key]
    monkeypatch.setattr(replay, 'run_selector', monitored_run)
    monkeypatch.setattr(replay.np, 'load', Archive)
    result = replay.run_unit(cohort, 'forecast_day', 1, run_seed=123)
    assert result['original_cora_selected_index'] == 14
    assert result['equal_decision_budget'] and result['new_decision_budget'] == 2816
    assert finished == ['ok', 'ok', 'ok']
    for row in result['records']:
        assert len(row['queries']) == 2816
        assert {q['index'] for q in row['queries']} <= {14, 0, 1, 2, 3, 4, 5, 6, 18, 24, 30}
        assert row['selected_index'] in range(36)
        assert row['evaluation']['cora_regret'] == pytest.approx(0.)
    assert replay.sha256(bank) == before[0] and replay.sha256(original) == before[1]
    assert any('reconstructed' in item for item in result['limitations'])


def test_corrupted_bank_and_inconsistent_keys_are_rejected(tmp_path):
    proto, root, original, bank, manifest_path = cohort_fixture(tmp_path)
    cohort = replay.load_cohort(proto, root, original)
    data = json.loads(manifest_path.read_text())
    data['episode_keys']['reference'][0] = 1
    write(manifest_path, data)
    with pytest.raises(ValueError, match='keys'):
        replay.run_unit(cohort, 'forecast_day', 1, run_seed=0, methods=['q_learning'])
    data['episode_keys']['reference'][0] = 2817
    write(manifest_path, data)
    bank.write_bytes(b'changed')
    with pytest.raises(ValueError, match='hash'):
        replay.run_unit(cohort, 'forecast_day', 1, run_seed=0, methods=['q_learning'])


def test_output_cannot_be_placed_in_recovered_source(tmp_path, monkeypatch):
    proto, root, original, _, _ = cohort_fixture(tmp_path)
    output = root / 'units' / '1' / 'new-results'
    monkeypatch.setattr(sys, 'argv', [
        'run_retrospective_brasier_external.py', '--protocol', str(proto),
        '--reconstructed-root', str(root), '--original-results', str(original),
        '--output', str(output), '--run-seed', '1',
    ])
    with pytest.raises(ValueError, match='archived input'):
        replay.main()
    assert not output.exists()

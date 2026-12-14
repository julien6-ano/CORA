import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import compare_paired_bounds_development as module


def test_compare_bank_uses_same_contrasts_and_reports_widths():
    values = np.full((3, 64), .4)
    result = module.compare_bank(values, baseline=1, delta=.01)
    assert result['status'] == 'ok' and result['contrast_count'] == 2
    assert 0 <= result['predictable_median_width'] <= 2
    assert 0 <= result['previous_median_width'] <= 2
    assert result['empty_count'] == 0


def test_incomplete_archived_pilot_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(module, 'SEEDS', {'forecast_day': [123]})
    monkeypatch.setattr(module, 'PREFIXES', (2, 4))
    monkeypatch.setattr(module, 'audit', lambda root: {'verified_prefixes': [
        {'context': 'forecast_day', 'seed': 123, 'prefix': 2}]})
    with pytest.raises(ValueError, match='complete'):
        module.compare(tmp_path)


def test_family_allocation_and_diagnostic_scope(monkeypatch, tmp_path):
    monkeypatch.setattr(module, 'SEEDS', {'forecast_day': [123]})
    monkeypatch.setattr(module, 'PREFIXES', (4,))
    monkeypatch.setattr(module, 'audit', lambda root: {'verified_prefixes': [
        {'context': 'forecast_day', 'seed': 123, 'prefix': 4}]})
    folder = tmp_path / 'units' / '123'
    folder.mkdir(parents=True)
    (folder / 'manifest.json').write_text(json.dumps({'baseline': 0}))
    values = np.array([[.4] * 4, [.3] * 4])
    np.savez_compressed(folder / 'prefix-4.npz', observations_indices=[0, 1],
                        observations_normalized_return=values, reference_indices=[0, 1],
                        reference_normalized_return=values)
    result = module.compare(tmp_path)
    assert result['family_banks'] == 2
    assert result['error_per_bank_horizon'] == pytest.approx(.025)
    assert len(result['rows']) == 2 and 'not a pre-registered' in result['scope']
    assert 'not boxes for individual organization means' in result['center_scope']

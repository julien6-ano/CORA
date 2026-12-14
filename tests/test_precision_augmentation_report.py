"""Trace reports retain negative outcomes and need no numerical backend."""
import builtins
import importlib.util
from pathlib import Path
import json

import pytest

from cora.server.storage import atomic_json, digest

SPEC = importlib.util.spec_from_file_location('precision_report',
    Path(__file__).resolve().parents[1] / 'scripts/report_icaps_precision_augmentation.py')
report = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(report)


def fixture(root):
    atomic_json(root / 'frozen_protocol.json', {'fingerprint': 'fixture'})
    atomic_json(root / 'summary.json', {'fingerprint': 'fixture', 'included_worlds': 1,
        'expected_worlds': 1, 'primary_design_contrasts': {}, 'groups': {},
        'secondary_paired_regret': {'worse': {'paired_worlds': 1, 'mean': .3,
                                             'family_adjusted_interval': [.2, .4]}}})
    unit = root / 'units/world_1'
    atomic_json(unit / 'result.json', {'seed': 1, 'records': [{'plan_key': 'fixture',
        'residual': 'misspecified', 'metrics': {'proposal_harmful': True, 'proposal_regret': .3}}]})
    atomic_json(unit / 'COMPLETED.json', {'schema_version': 1, 'result': 'result.json',
        'files': {'result.json': digest(unit / 'result.json')}})
    atomic_json(root / 'COMPLETED.json', {'schema_version': 1,
        'coverage': {'completed_worlds': 1}, 'files': {
            str(p.relative_to(root)): digest(p) for p in root.rglob('*') if p.is_file()}})


def test_report_keeps_unfavorable_worlds_without_estimator_or_simulator(tmp_path, monkeypatch):
    source = tmp_path / 'source'; fixture(source)
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.split('.')[0] in {'cora', 'jax', 'jaxmarl', 'numpy', 'scipy'}:
            raise AssertionError('Report tried to import an estimator or simulator')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    result = report.build(source, tmp_path / 'report')
    assert result['individual_rows'] == 1 and result['outcome_filter'] == 'none'
    assert 'True' in (tmp_path / 'report/individual_metrics.csv').read_text()
    assert '1 des 1 intervalles' in (tmp_path / 'report/index.html').read_text()
    assert result['new_observations'] == result['physical_episodes'] == 0


def test_report_rejects_corruption_and_overwrite(tmp_path):
    source = tmp_path / 'source'; fixture(source)
    report.build(source, tmp_path / 'report')
    with pytest.raises(ValueError, match='immutable'):
        report.build(source, tmp_path / 'report')
    (source / 'units/world_1/result.json').write_text('{}')
    with pytest.raises(ValueError, match='altered'):
        report.build(source, tmp_path / 'new-report')

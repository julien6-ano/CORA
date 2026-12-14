"""Import integrity and idempotence; no BRASIER simulator calls."""
import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('brasier_import',ROOT/'scripts/import_brasier_campaign.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def fixture_source(root):
    (root/'src/brasier').mkdir(parents=True);(root/'src/brasier/__init__.py').write_text('# input snapshot\n')
    for scenario in ('forecast_day','open_season'):
        folder=root/'outputs/cora'/scenario;folder.mkdir(parents=True)
        for seed,kind in enumerate(('truth','experiment','calibration')):
            np.savez_compressed(folder/f'bank_{kind}.npz',**{'return':np.zeros((2,3))})
            (folder/f'bank_{kind}.json').write_text(json.dumps({'catalogue':[[0],[1]],'baseline':0,'episodes':3,'seed':seed}))
        (folder/'decisions.jsonl').write_text(json.dumps({'method':'active__plain','budget':8,'seed':0,'episodes':8,'status':'ok'})+'\n')


def test_import_idempotence_and_corruption(tmp_path):
    origin=tmp_path/'source';fixture_source(origin);dest=tmp_path/'import'
    assert module.import_campaign(origin,dest)==dest
    assert module.import_campaign(origin,dest)==dest
    (dest/'campaign/forecast_day/bank_truth.npz').write_bytes(b'altered')
    with pytest.raises(ValueError,match='altered'):module.import_campaign(origin,dest)


def test_import_refuses_source_version_mix(tmp_path):
    origin=tmp_path/'source';fixture_source(origin);dest=tmp_path/'import';module.import_campaign(origin,dest)
    (origin/'src/brasier/__init__.py').write_text('# changed source\n')
    with pytest.raises(ValueError,match='conflicts'):module.import_campaign(origin,dest)

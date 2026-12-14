import json
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from cora.reconfiguration.physical import NativeAdapter,load_brasier

ROOT=Path(__file__).resolve().parents[1]
PLAN=ROOT/'configs/brasier_pressure_development_pilot_20261205.json'

@pytest.mark.parametrize('context',['forecast_day','open_season'])
def test_pressure_variants_keep_catalogue_and_change_native_parameters(context,monkeypatch):
    p=json.loads(PLAN.read_text());load_brasier()
    from brasier.cora_bridge import SCENARIOS
    original=SCENARIOS[context];catalogues=[];costs=[]
    for params in p['regimes'].values():
        monkeypatch.setitem(SCENARIOS,context,replace(original,env={**original.env,**params}))
        a=NativeAdapter({'domain':'brasier','context':context,'controller':'scripted_fixed'},
                        {'gamma':1.,'horizon':{'brasier':120},'edit_cost':.25,'chunk_steps':120},p['scene_seeds'][context])
        assert all(getattr(a.env.config,k)==v for k,v in params.items())
        catalogues.append(a.assignments.copy());costs.append(a.costs.copy())
    assert all(np.array_equal(catalogues[0],x) for x in catalogues[1:])
    assert all(np.array_equal(costs[0],x) for x in costs[1:])

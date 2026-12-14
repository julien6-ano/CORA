import importlib.util
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
spec=importlib.util.spec_from_file_location('prospective_pathwise_jaxnav',Path(__file__).resolve().parents[1]/'scripts/prospective_pathwise_jaxnav.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_path_model_diagnoses_order_effect_and_selector_is_blind_to_reference():
    world={'path_returns':[0.,1.,1.,2.1,1.9],'minimax_path_model_residual':.1}
    a=m.choose(world,.2);b=m.choose({**world,'path_returns':[0.,1.,1.,-10.,10.]},.2)
    assert a['selector']==b['selector']
    assert a['selector']['selected_path_index']==3
    assert a['h3_minimax_residual']==pytest.approx(.1)
    order=m.choose(world,.2,order_sensitive=True)
    assert order['unsupported_paths']==[3,4]
    assert order['h3_minimax_residual']==pytest.approx(0.)
    assert order['selector']['selected_path_index'] in m.E


def test_full_dynamic_assignments_and_costs():
    m.checked_paths()
    plan=m.path_catalogue(m.PATHS,m.EDGES,0)
    assert [r['cost'] for r in plan['paths']]==pytest.approx([0.,.01,.01,.02,.02])
    x=m.assignments()
    assert x.shape==(5,2,6)
    assert np.array_equal(x[0,0],x[0,1])
    assert np.array_equal(x[1,0],x[1,1])
    assert np.array_equal(x[2,0],x[2,1])
    assert not np.array_equal(x[3,0],x[4,0])
    assert np.array_equal(x[3,1],x[4,1])
    assert not set(m.PILOT)&set(m.FINAL)

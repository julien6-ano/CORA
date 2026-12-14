import json
import numpy as np
import pytest
from cora.benchmarks.coverage import prepare,execute
from cora.benchmarks.methods import run_method

def test_heldout_query_design_preserves_decision_space():
    trial,settings=prepare({'query_order':1},0)
    decisions,logs=run_method('cora',trial.public,trial.observe,[4,8],0,settings)
    assert all(sum(log['intervention'])<=1 for log in logs)
    assert trial.public.valid.sum()==16
    assert len(decisions[-1]['value_identifiable'])==16
    assert not all(decisions[-1]['value_identifiable'])

def test_constraints_apply_to_g_design():
    t,c=prepare({'forbidden_pairs':[[0,3]],'query_order':2},1)
    _,logs=run_method('linear_g_optimal',t.public,t.observe,[4],0,c)
    assert all(t.public.valid[x['index']] and sum(x['intervention'])<=2 for x in logs)

def test_oracle_changes_not_leaked_into_features():
    sparse,_=prepare({},0);extra,_=prepare({'extra_edges':True},0)
    assert np.array_equal(sparse.truth,extra.truth)
    assert len(extra.public.family)>len(sparse.public.family)

def test_coverage_run_resume_and_mutation_guard(tmp_path):
    cfg=tmp_path/'config.json';cfg.write_text(json.dumps({'seeds':[0],'budgets':[2],'methods':['cora','no_op'],'conditions':[{'id':'heldout','query_order':1}]}))
    out=tmp_path/'results';execute(cfg,out,smoke=True)
    path=out/'heldout/seed_0/cora.json';before=path.read_bytes()
    execute(cfg,out,smoke=True);assert path.read_bytes()==before
    assert json.loads((out/'audit.json').read_text())['complete']
    cfg.write_text(cfg.read_text()+' ')
    with pytest.raises(ValueError,match='Source/config changed'):execute(cfg,out,smoke=True)

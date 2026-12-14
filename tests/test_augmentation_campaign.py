"""Budget/phase isolation and prospective protocol tests; no physical training."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import pytest
from cora.reconfiguration.protocols import default_config,validate_config,staged,resource_counts
from cora.reconfiguration.selection import decide
from cora.reconfiguration.execution import AnalyticAdapter,ObservationService,execute_item,stream_seed
from cora.reconfiguration.campaign import final_gate
from cora.server.storage import read_json,verify_unit


def public_fixture():
    return {'features':np.eye(2).tolist(),'baseline':0,'targets':[0,1],'experiment_indices':[0,1],
            'deployment_costs':[0.,.01],'controller':'test'}


def test_proposal_and_confirmation_fresh_disjoint_and_budget_accounted():
    c=default_config();c['design_max_expansions']=1;calls=[]
    def observe(i,phase):calls.append((i,phase));return [0.,1.][i]
    result=decide(public_fixture(),observe,'uniform_bias',128,1,c)
    assert result['selected_index']==1
    assert len(calls)==result['queries']==128
    assert result['proposal_queries']==64 and result['confirmation_queries']==64
    assert [phase for _,phase in calls]==['proposal']*64+['confirmation']*64
    assert result['confirmation']['structural_bound_used'] is False
    assert not result['proposal_certificate_established']


def test_unknown_span_and_direct_small_budget_do_not_impute_predictions():
    c=default_config();p=public_fixture();p['experiment_indices']=[0]
    result=decide(p,lambda i,phase:.2,'uniform_variance',8,1,c)
    assert result['selected_index']==0 and result['predictions_before_confirmation'][1] is None
    assert result['confirmation'] is None


def test_noop_uses_no_experiment_and_default_config_stages_disjoint():
    c=default_config();validate_config(c)
    assert decide(public_fixture(),lambda *a:pytest.fail('Noop made query'),'no_op',8,1,c)['queries']==0
    stages=[staged(c,k) for k in ('development','pilot','final')]
    sets=[{s for p in a['profiles'] for s in p['seeds']} for a in stages]
    assert all(not (sets[i]&sets[j]) for i in range(3) for j in range(i))
    assert resource_counts(c)['physical_episode_ceiling']>0
    assert len(c['profiles'])==9
    with pytest.raises(ValueError):validate_config({**c,'gamma':2})


def test_shared_proposal_logged_once_and_phase_seeds_differ(tmp_path):
    c=staged(default_config(),'development');p=c['profiles'][0];a=AnalyticAdapter(p,c,70000)
    left=ObservationService(tmp_path,a,p,70000,8,'uniform_bias')
    right=ObservationService(tmp_path,a,p,70000,8,'uniform_variance')
    assert left.sample(0,'proposal')==right.sample(0,'proposal')
    assert right.log[0]['shared_completed_measurement']
    assert len(list(tmp_path.glob('observations/**/value.json')))==1
    assert stream_seed(1,'reference',0)!=stream_seed(1,'confirmation',0)
    left.sample(0,'confirmation');right.sample(0,'confirmation')
    assert left.log[-1]['source_key']!=right.log[-1]['source_key']


def test_final_gate_fails_closed_for_pending_or_simulated_review(tmp_path):
    with pytest.raises(ValueError,match='absent'):final_gate(None,{},default_config())
    path=tmp_path/'review.json';path.write_text(json.dumps({'decision':'proceed_to_independent_assessment','external_review_received':False}))
    with pytest.raises(ValueError,match='external'):final_gate(path,{},default_config())


def test_interrupted_method_reuses_sealed_queries_without_duplicate_results(tmp_path,monkeypatch):
    import cora.reconfiguration.execution as execution
    c=staged(default_config(),'development');p=deepcopy(c['profiles'][0]);p['methods']=['uniform_bias','no_op']
    original=execution.decide
    def interrupt(public,observe,*args):observe(0,'proposal');raise InterruptedError('test interruption')
    monkeypatch.setattr(execution,'decide',interrupt)
    with pytest.raises(InterruptedError):execute_item(tmp_path,c,p,p['seeds'][0])
    first=list(tmp_path.glob('observations/**/value.json'));assert first
    monkeypatch.setattr(execution,'decide',original)
    execute_item(tmp_path,c,p,p['seeds'][0]);execute_item(tmp_path,c,p,p['seeds'][0])
    assert len(list(tmp_path.glob('units/**/B_8/result.json')))==2
    rows=[read_json(f) for f in tmp_path.glob('units/**/B_8/result.json')]
    assert sum(r['queries'] for r in rows)<=8
    for folder in tmp_path.glob('units/**/B_8'):verify_unit(folder)


def test_portable_export_import_and_trace_only_rebuild(tmp_path,monkeypatch):
    import sys
    import cora.reconfiguration.campaign as campaign
    from cora.server.storage import ROOT,import_bundle,export_bundle,atomic_json,identity,digest,inventory
    from cora.reconfiguration.analysis import analyze
    config=default_config();config['profiles']=config['profiles'][:1];config['profiles'][0]['methods']=['uniform_variance','no_op']
    monkeypatch.setattr(campaign,'sources_identity',lambda:{'README.md':digest(ROOT/'README.md')})
    root=campaign.prepare(tmp_path/'remote'/'run-portable',config,'development')
    resolved=read_json(root/'resolved_config.json');p=resolved['profiles'][0]
    execute_item(root,resolved,p,p['seeds'][0]);assert inventory(root)['complete']
    atomic_json(root/'status.json',{'state':'completed'})
    bundle=export_bundle(root);destination=import_bundle(bundle,tmp_path/'different-local-path')
    assert import_bundle(bundle,tmp_path/'different-local-path')==destination
    for name in ('jaxmarl','brasier'):monkeypatch.setitem(sys.modules,name,None)
    server=analyze(root,True);local=analyze(destination,True)
    assert read_json(server/'statistics.json')==read_json(local/'statistics.json')
    assert list(local.glob('*.png'))
    source=next((bundle/'payload').rglob('result.json'));source.write_text('altered')
    with pytest.raises(ValueError,match='altered'):import_bundle(bundle,tmp_path/'new-target')


def test_augmentation_grid_configuration_uses_same_accounting_and_module():
    from cora.server.grid5000 import checked_config
    from cora.server.storage import ROOT
    config=read_json(ROOT/'configs/grid5000/augmentation_rennes.json')
    assert checked_config(config)['cores']==8 and config['workers']==4
    config['workers']=5
    with pytest.raises(ValueError):checked_config(config)


def test_legacy_allocations_are_preserved_once_and_unknown_usage_is_reserved(tmp_path):
    from cora.constrained.budget import carryover,reserve,CAPS
    path=tmp_path/'shared-ledger.json'
    entries={'old-oar':{'stage':'pilot','cores':8,'reserved_core_hours':8.,'state':'unknown'}}
    carryover(path,'receipt',entries);carryover(path,'receipt',entries)
    assert len(read_json(path)['allocations'])==1
    reserve(path,'new','pilot',8,3600)
    assert len(read_json(path)['allocations'])==2
    with pytest.raises(ValueError,match='ceiling'):reserve(path,'too-many','pilot',8,7*3600)


def test_all_six_methods_produce_explicit_results_at_small_budget(tmp_path):
    c=staged(default_config(),'development');p=c['profiles'][0]
    execute_item(tmp_path,c,p,p['seeds'][0])
    rows=[read_json(f) for f in tmp_path.glob('units/**/B_8/result.json')]
    assert len(rows)==6 and {r['method'] for r in rows}==set(p['methods'])
    for row in rows:
        assert row['queries']<=8
        assert row['decision'].get('proposal_certificate_established',False) is False
        assert row['target_count']==7


def test_public_augmentation_rejects_private_values_and_unreachable_targets():
    from cora.reconfiguration.augmentation_cli import design
    from cora.server.storage import ROOT
    public=read_json(ROOT/'examples/augmentation/indirect_probe.json')
    with pytest.raises(ValueError,match='private'):design({**public,'oracle_values':[0]*7})
    public['edges']=[]
    with pytest.raises(ValueError,match='reachable'):design(public)


def test_unexperimentable_composition_cannot_be_confirmed_or_adopted():
    c=default_config();p={'features':[[1.,0.],[1.,1.],[1.,2.]],'baseline':0,'targets':[0,1,2],
                         'experiment_indices':[0,1],'deployment_costs':[0.,0.,0.],'controller':'test'}
    calls=[]
    def observe(i,phase):
        assert i in (0,1);calls.append((i,phase));return float(i)
    r=decide(p,observe,'uniform_variance',32,1,c)
    assert r['proposed_index']==2 and r['selected_index']==0
    assert r['confirmation']['available'] is False and r['confirmation_queries']==0
    assert r['queries']==len(calls)==16


def test_calibrated_noise_hint_is_not_treated_as_an_established_bound():
    c=default_config();p=public_fixture();p.update(noise_proxy_normalized=.001,noise_proxy_established=False)
    result=decide(p,lambda i,phase:float(i),'uniform_bias',128,1,c)
    assert result['confirmation']['known_noise_proxy']==.5
    p.update(noise_proxy_normalized=.05,noise_proxy_established=True,noise_proxy_provenance='explicit controlled generator')
    result=decide(p,lambda i,phase:float(i),'uniform_bias',128,1,c)
    assert result['confirmation']['known_noise_proxy']==.05
    assert result['confirmation']['radius']<.1

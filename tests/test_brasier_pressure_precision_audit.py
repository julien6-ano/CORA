import hashlib,json,math,sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_brasier_pressure_precision_development import audit
from cora.constrained.features import BlockFeatures
from cora.reconfiguration.paired_concentration import paired_intervals

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def fixture_run(path):
 (path/'snapshot/configs').mkdir(parents=True);(path/'snapshot.tar.gz').write_bytes(b'test')
 plan=path/'snapshot/configs/brasier_pressure_precision_development_20261205.json'
 plan.write_text(json.dumps({'interaction_rectangle':[[0,0],[0,1],[1,0],[1,1]],'noise_failure_probability':.05}))
 seed=1;unit={'context':'forecast_day','seed':seed,'regime':'central'}
 (path/'manifest.json').write_text(json.dumps({'snapshot_sha256':digest(path/'snapshot.tar.gz'),'protocol_sha256':digest(plan),'units':[unit]}))
 folder=path/'units/forecast_day-1-central';folder.mkdir(parents=True)
 states=[(i,j) for i in range(6) for j in range(6)];features=BlockFeatures((6,6)).matrix(states)
 obs=np.full((12,256),.5);ref=np.full((36,256),.5);idx=np.arange(12);cost=np.zeros(36)
 bank=folder/'banks.npz';np.savez_compressed(bank,observations=obs,reference=ref,costs=cost,observation_indices=idx,features=features,assignments=np.zeros((36,6)),observation_keys=np.arange(256),reference_keys=np.arange(256,512))
 band=paired_intervals(obs,0,.05);paired=[{'organization':int(idx[j]),'mean_gain_before_cost':float(band['mean'][k]),'radius':float(band['radius'][k]),'cost':0.,'net_gain_lower':float(band['lower'][k])} for k,j in enumerate(band['indices'])]
 scores={'status_quo':{'selected':0,'untested':False,'abstained':True,'regret_reference_point':0.,'harm_reference_class':'not_harmful'}}
 row={**unit,'banks_sha256':digest(bank),'protocol_sha256':digest(plan),'scores':scores,'selection':{k:0 for k in ('conditioned','affine','best_observed','best_observed_mean','point_estimate','status_quo')},'baseline':0,'paired_observations':paired,
      'interaction':{'states':[[0,0],[0,1],[1,0],[1,1]],'mean':0.,'radius':28*math.log(4/.05)/(3*255),'lower':-28*math.log(4/.05)/(3*255),'upper':28*math.log(4/.05)/(3*255)}}
 (folder/'result.json').write_text(json.dumps(row));return bank


def test_audit_recomputes_paired_gain_and_interaction(tmp_path,monkeypatch):
 import audit_brasier_pressure_precision_development as module
 monkeypatch.setattr(module,'partition_seeds',lambda *args,**kwargs:{'observations':list(range(256)),'reference':list(range(256,512))})
 monkeypatch.setattr(module,'fixed_experiments',lambda *args,**kwargs:list(range(12)))
 monkeypatch.setattr(module,'choose',lambda *args,**kwargs:{k:0 for k in ('conditioned','affine','best_observed','best_observed_mean','point_estimate','status_quo')})
 bank=fixture_run(tmp_path);result=audit(tmp_path)
 assert result['status']=='complete' and len(result['verified'])==1
 assert result['verified'][0]['interaction_familywise_bonferroni']['radius']>=result['verified'][0]['interaction']['radius']
 bank.write_bytes(b'changed')
 with pytest.raises(ValueError,match='identity or hash'):audit(tmp_path)

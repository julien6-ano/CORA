#!/usr/bin/env python3
"""Audit the frozen 256-episode BRASIER pressure pilot, retaining failures."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from cora.constrained.features import BlockFeatures
from cora.reconfiguration.paired_concentration import paired_intervals
from cora.reconfiguration.prospective_brasier import partition_seeds, fixed_experiments
from cora.reconfiguration.physical import hoeffding_radius
from run_decision_probe_campaign import choose

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def audit(run):
 run=Path(run);manifest=json.loads((run/'manifest.json').read_text());plan=run/'snapshot/configs/brasier_pressure_precision_development_20261205.json'
 if sha(run/'snapshot.tar.gz')!=manifest['snapshot_sha256'] or sha(plan)!=manifest['protocol_sha256']:raise ValueError('Frozen snapshot or protocol differs')
 protocol=json.loads(plan.read_text());signatures={};verified=[];missing=[]
 for unit in manifest['units']:
  context,regime,seed=unit['context'],unit['regime'],unit['seed'];folder=run/'units'/f'{context}-{seed}-{regime}';p=folder/'result.json';bank=folder/'banks.npz'
  if not p.exists() or not bank.exists():missing.append(unit);continue
  d=json.loads(p.read_text())
  if any(d[k]!=unit[k] for k in unit) or d['banks_sha256']!=sha(bank) or d['protocol_sha256']!=manifest['protocol_sha256']:raise ValueError('Invalid unit identity or hash')
  with np.load(bank) as a:
   obs,ref,cost,indices,features=(a[k] for k in ('observations','reference','costs','observation_indices','features'))
   if obs.shape!=(12,256) or ref.shape!=(36,256) or cost.shape!=(36,) or not np.isfinite(obs).all() or not np.isfinite(ref).all() or np.any((obs<0)|(obs>1)) or np.any((ref<0)|(ref>1)):
    raise ValueError('Invalid data shape or support')
   if set(a['observation_keys'].tolist()) & set(a['reference_keys'].tolist()):raise ValueError('Overlap in episode partitions')
   expected_keys=partition_seeds(seed,context,{'calibration':1,'observations':256,'reference':256})
   if a['observation_keys'].tolist()!=expected_keys['observations'] or a['reference_keys'].tolist()!=expected_keys['reference']:
    raise ValueError('Recorded episode keys differ from deterministic partition')
   states=[(i,j) for i in range(6) for j in range(6)];all_features=BlockFeatures((6,6)).matrix(states)
   state_rows=[]
   for row in features:
    pos=np.flatnonzero(np.all(all_features==row,axis=1))
    if len(pos)!=1:raise ValueError('Feature catalogue mismatch')
    state_rows.append(states[pos[0]])
   accessible=[i for i,state in enumerate(state_rows) if state not in {(1,1),(2,2)}]
   if indices.tolist()!=fixed_experiments(features,d['baseline'],accessible,12):raise ValueError('Observation design differs')
   rho=hoeffding_radius(0.,1.,256,.05/12)
   reselected=choose(features,indices.tolist(),obs.mean(axis=1),np.full(12,rho),cost,d['baseline'],list(range(36)),.1)
   for name in ('conditioned','affine','best_observed','best_observed_mean','point_estimate','status_quo'):
    if d['selection'][name]!=reselected[name]:raise ValueError('Recomputed decision differs')
   signature={k:a[k].tolist() for k in ('observation_indices','assignments','observation_keys','reference_keys','features','costs')};key=f'{context}/{seed}'
   if key in signatures and signatures[key]!=signature:raise ValueError('Access, keys, features, catalogue or costs differ across regimes')
   signatures[key]=signature
   means=ref.mean(axis=1)-cost
   for name,scored in d['scores'].items():
    idx=scored['selected']
    if idx!=d['selection'][name] or not np.isclose(scored['regret_reference_point'],np.max(means)-means[idx],atol=1e-10):raise ValueError('Invalid score')
   desired=BlockFeatures((6,6)).matrix(protocol['interaction_rectangle']);found=[]
   for row in desired:
    pos=np.flatnonzero(np.all(features==row,axis=1))
    if len(pos)!=1:raise ValueError('Interaction state missing/ambiguous')
    found.append(pos[0])
   delta=ref[found[0]]-ref[found[1]]-ref[found[2]]+ref[found[3]];n=len(delta);log=np.log(4/protocol['noise_failure_probability'])
   radius=np.sqrt(2*delta.var(ddof=1)*log/n)+28*log/(3*(n-1))
   family_log=np.log(4*len(manifest['units'])/protocol['noise_failure_probability'])
   family_radius=float(np.sqrt(2*delta.var(ddof=1)*family_log/n)+28*family_log/(3*(n-1)))
   family_interaction={'mean':float(delta.mean()),'radius':family_radius,
                       'lower':max(-2.,float(delta.mean())-family_radius),
                       'upper':min(2.,float(delta.mean())+family_radius),
                       'family_size':len(manifest['units']),'family_alpha':protocol['noise_failure_probability']}
   inter=d['interaction']; expected_lower=max(-2.,float(delta.mean())-radius); expected_upper=min(2.,float(delta.mean())+radius)
   if (inter.get('states')!=protocol['interaction_rectangle'] or not np.isclose(inter['mean'],delta.mean(),atol=1e-12) or
       not np.isclose(inter['radius'],radius,atol=1e-12) or not np.isclose(inter['lower'],expected_lower,atol=1e-12) or
       not np.isclose(inter['upper'],expected_upper,atol=1e-12)):raise ValueError('Interaction calculation differs')
   base=np.flatnonzero(indices==d['baseline']);bands=paired_intervals(obs,int(base[0]),protocol['noise_failure_probability'])
   for k,row in enumerate(d['paired_observations']):
    j=bands['indices'][k]
    if (row['organization']!=int(indices[j]) or not np.isclose(row['mean_gain_before_cost'],bands['mean'][k],atol=1e-12) or
        not np.isclose(row['radius'],bands['radius'][k],atol=1e-12) or not np.isclose(row['cost'],cost[indices[j]],atol=1e-12) or
        not np.isclose(row['net_gain_lower'],bands['lower'][k]-cost[indices[j]],atol=1e-12)):raise ValueError('Paired gain differs')
  verified.append({'context':context,'seed':seed,'regime':regime,'interaction':d['interaction'],
       'positive_net_lcb_count':sum(x['net_gain_lower']>0 for x in d['paired_observations']),
       'paired_radius_median':float(np.median([x['radius'] for x in d['paired_observations']])),
       'interaction_familywise_bonferroni':family_interaction,
       'selection':{k:{'selected':v['selected'],'untested':v['untested'],'abstained':v['abstained'],
                        'regret_reference_point':v['regret_reference_point'],'harm_reference_class':v['harm_reference_class']} for k,v in d['scores'].items()}})
 return {'status':'complete' if not missing else 'partial', 'verified':verified,'missing':missing,
         'caveat':'Development pilot; two territories per context, individual and posthoc Bonferroni-family interaction intervals; H3 assumed, reference finite; no confirmatory inference.'}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 r=audit(a.run);a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps(r,indent=2,allow_nan=False))

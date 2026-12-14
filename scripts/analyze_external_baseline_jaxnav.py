#!/usr/bin/env python3
"""Frozen external-baseline JaxNav analysis of audited new complete units.

The sealed source and every unit manifest are checked before reading any
results. Every method sees public metadata and only its guarded query callback;
the reference is used for metrics after all methods have made their decisions.
"""
from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
from collections import Counter
import numpy as np
from cora.reconfiguration.external_jaxnav_comparison import (run_fixed,run_capped_rage,run_alieva_single_phase,run_complete_budget_100,run_complete_budget_256,run_complete_published,run_zhu_budget_256)
from cora.reconfiguration.confirmatory_analysis import paired_scene_bootstrap
from cora.reconfiguration.prospective_jaxnav import swap_paths

ROOT=Path(__file__).resolve().parents[1]

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def verify(seal_path, units):
    root=ROOT.resolve();seal_path=seal_path.resolve(strict=True)
    if not seal_path.is_relative_to(root):raise ValueError('Seal outside workspace')
    seal=json.loads(seal_path.read_text())
    if seal.get('format')!='cora-external-baseline-jaxnav-v1':raise ValueError('Incorrect seal format')
    expected=dict(seal['source_hashes']);expected.update(seal['comparison_sources_sha256'])
    expected[seal['protocol']]=seal['protocol_sha256'];expected[seal['comparison_spec']]=seal['comparison_spec_sha256'];expected[seal['comparison_snapshot']]=seal['comparison_snapshot_sha256']
    own=str(Path(__file__).resolve().relative_to(root))
    if own not in seal['comparison_sources_sha256']:raise ValueError('Analysis itself absent from seal')
    for name,value in expected.items():
        target=(root/name).resolve(strict=True)
        if not target.is_relative_to(root) or not target.is_file() or digest(target)!=value:raise ValueError('Frozen source mismatch: '+name)
    proto=json.loads((root/seal['protocol']).read_text());spec=json.loads((root/seal['comparison_spec']).read_text())
    if spec['cohort']['scenes_per_context_target']!=len(seal['assessment_seeds']):raise ValueError('Scene count mismatch')
    found={}
    for status in units.rglob('status.json'):
        s=json.loads(status.read_text());seed=s.get('seed')
        if seed in found or seed not in seal['assessment_seeds'] or s.get('status')!='complete' or s.get('domain')!='jaxnav' or s.get('seal_sha256')!=digest(seal_path) or s.get('protocol_sha256')!=seal['protocol_sha256'] or s.get('source_integrity_after_execution')!='verified':raise ValueError('Invalid or duplicate unit')
        manifest=json.loads((status.parent/'manifest.json').read_text())
        if 'results.json' not in manifest['files']:raise ValueError('Missing results in manifest')
        for name,value in manifest['files'].items():
            target=(status.parent/name).resolve(strict=True)
            if not target.is_relative_to(status.parent.resolve()) or digest(target)!=value:raise ValueError('Unit manifest mismatch: '+str(target))
        found[seed]=status.parent/'results.json'
    if set(found)!=set(seal['assessment_seeds']):raise ValueError('Incomplete cohort: %d of %d'%(len(found),len(seal['assessment_seeds'])))
    return seal,proto,spec,found


def decisions(plan,eta,observe):
    out={};errors=[]
    def run(group,name,fn):
        start=time.perf_counter()
        try:out.setdefault(group,{})[name]={'decision':fn(),'duration_seconds':time.perf_counter()-start}
        except Exception as e:errors.append({'group':group,'method':name,'exception':type(e).__name__,'message':str(e)})
    fixed_counts=plan['counts']
    run('restricted_12','fixed',lambda:run_fixed(plan,eta,observe))
    run('restricted_12','capped_rage',lambda:run_capped_rage(plan,observe))
    run('restricted_12','alieva_single_phase',lambda:run_alieva_single_phase(plan,observe))
    return out,errors


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seal',required=True,type=Path);p.add_argument('--units',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
 if a.output.exists():raise ValueError('Refusing to overwrite')
 seal,proto,spec,found=verify(a.seal,a.units);groups={f'{c}/{g}':[] for c in ('isolated','shared') for g in ('restricted_12','full_100','full_256')};failures=[]
 for iteration,seed in enumerate(seal['assessment_seeds']):
  data=json.loads(found[seed].read_text())
  for context in ('isolated','shared'):
   old=proto['plans'][f'jaxnav/{context}/restricted'];full=proto['plans'][f'jaxnav/{context}/full'];plan={k:old[k] for k in ('features','accessible','targets','baseline')};plan['counts']=old['plan']['decision'];plan['costs']=swap_paths(old['states'])['costs'];eta=old['eta'];full_plan={k:full[k] for k in ('features','accessible','targets','baseline')};full_plan['costs']=swap_paths(full['states'])['costs']
   ref=np.asarray(data[context]['reference'],float)
   if ref.shape!=(len(plan['targets']),) or not np.isfinite(ref).all():raise ValueError('Invalid deterministic reference')
   for access in ('restricted','full'):
    oldview=data[context]['views'][access]['decision']
    if max(abs(ref[i]-y) for i,y in zip(oldview['experiments'],oldview['means']))>1e-6:raise ValueError('Reference disagrees with independently simulated fixed probes')
   # The closure acts as a service; no selector can inspect unrequested values.
   def observe(i,step):return float(ref[i])
   raw,errors=decisions(plan,eta,observe)
   for budget in (100,256):
    key=f'full_{budget}';raw[key]={}
    methods=['cora','od_linbai','sequential_halving','alieva_multiphase']+(['zhu_fixed_budget'] if budget==256 else [])
    for method in methods:
     start=time.perf_counter()
     try:
      if method=='cora':result=(run_complete_budget_100 if budget==100 else run_complete_budget_256)(full_plan,eta,observe)
      elif method=='zhu_fixed_budget':result=run_zhu_budget_256(full_plan,observe)
      else:result=run_complete_published(full_plan,observe,method,budget=budget)
      raw[key][method]={'decision':result,'duration_seconds':time.perf_counter()-start}
     except Exception as e:errors.append({'group':key,'method':method,'exception':type(e).__name__,'message':str(e)})
   for err in errors:failures.append({'seed':seed,'context':context,**err})
   # No reference-based scoring before all methods have returned.
   net=ref-np.asarray(plan['costs']);oracle=max(net[plan['targets']]);base=plan['baseline']
   for group in ('restricted_12','full_100','full_256'):
    row={'seed':seed,'methods':{}};pool=raw.get(group,{})
    if group=='restricted_12' and 'fixed' in pool:
     fixed=pool['fixed']['decision']
     for m in ('cora','best_observed','point_estimate','status_quo','same_data_ols'):
      i=int(fixed[m]);row['methods'][m]={'selected':i,'regret':float(oracle-net[i]),'gain':float(net[i]-net[base]),'untested':i not in {q['index'] for q in fixed['queries']},'abstained':i==base,'harmful':bool(net[i]-net[base]<-1e-8),'queries':fixed['queries'],'duration_seconds':pool['fixed']['duration_seconds']}
     row['cora_status']=fixed['cora_status']
    for m,item in pool.items():
     if m=='fixed':continue
     d=item['decision'];i=int(d.get('cora',d.get('selected')));row['methods'][m]={'selected':i,'regret':float(oracle-net[i]),'gain':float(net[i]-net[base]),'untested':i not in {q['index'] for q in d['queries']},'abstained':i==base,'harmful':bool(net[i]-net[base]<-1e-8),'queries':d['queries'],'duration_seconds':item['duration_seconds'],'phases':d.get('phases',d.get('subroutines',[]))}
     if m=='cora':row['cora_status']=d['cora_status']
    groups[f'{context}/{group}'].append(row)
  if (iteration+1)%10==0:print(f'processed {iteration+1}/{len(found)} scenes; method failures {len(failures)}',flush=True)
 summary={}
 for key,rows in groups.items():
  group=key.split('/')[1];family={'restricted_12':4,'full_100':6,'full_256':8}[group];comparators={'restricted_12':['capped_rage','alieva_single_phase'],'full_100':['od_linbai','sequential_halving','alieva_multiphase'],'full_256':['od_linbai','sequential_halving','alieva_multiphase','zhu_fixed_budget']}[group];names=sorted({m for r in rows for m in r['methods']});item={'n_units':len(rows),'model_status':dict(Counter(r.get('cora_status','unavailable') for r in rows)),'methods':{},'paired_cora_minus':{}}
  for name in names:
   vals=[r['methods'][name] for r in rows if name in r['methods']];item['methods'][name]={'n':len(vals),'mean_regret':float(np.mean([v['regret'] for v in vals])),'mean_gain':float(np.mean([v['gain'] for v in vals])),'harmful':sum(v['harmful'] for v in vals),'abstentions':sum(v['abstained'] for v in vals),'untested':sum(v['untested'] for v in vals),'query_count_minmax':[min(len(v['queries']) for v in vals),max(len(v['queries']) for v in vals)],'mean_runtime_seconds':float(np.mean([v['duration_seconds'] for v in vals]))}
  for j,name in enumerate(comparators):
   usable=[r for r in rows if 'cora' in r['methods'] and name in r['methods']]
   if not usable:continue
   d=np.array([r['methods']['cora']['regret']-r['methods'][name]['regret'] for r in usable]);ci=paired_scene_bootstrap(d,d,family_size=family,seed=spec['analysis']['paired_interval']['seed']+j,repetitions=spec['analysis']['paired_interval']['bootstrap_repetitions'],alpha_scene=.05,alpha_reference=0.)
   item['paired_cora_minus'][name]={'n':len(usable),'mean':float(d.mean()),'cora_better':int((d< -1e-10).sum()),'cora_worse':int((d>1e-10).sum()),'ties':int((abs(d)<=1e-10).sum()),'bootstrap':ci,'complete_case_warning':len(usable)!=len(rows)}
  summary[key]=item
 out={'scope':'independent frozen JaxNav external-baseline cohort; fixed H3 marginal calibration and approximate family-corrected scene bootstrap','seal_sha256':digest(a.seal),'failures':failures,'summary':summary,'records':groups}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(summary,indent=2));
 if failures:raise SystemExit(1)
if __name__=='__main__':main()

#!/usr/bin/env python3
"""Independent post-analysis accounting audit of JaxNav external comparisons.

Recompute all recorded net gains/regrets and summary paired means, validate
query access/budgets and compare CORA fixed-plan choices to archived originals.
Does not rerun optimizers or establish their statistical assumptions.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from cora.reconfiguration.prospective_jaxnav import swap_paths

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('--seal',required=True,type=Path);p.add_argument('--units',required=True,type=Path);p.add_argument('--analysis',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
 if a.output.exists():raise ValueError('Refusing to overwrite')
 root=Path(__file__).resolve().parents[1];seal=json.loads(a.seal.read_text());proto=json.loads((root/seal['protocol']).read_text());data=json.loads(a.analysis.read_text());
 if data['seal_sha256']!=sha(a.seal):raise ValueError('Analysis seal mismatch')
 found={}
 for f in a.units.rglob('status.json'):
  status=json.loads(f.read_text());seed=status['seed']
  if seed in found or status['seal_sha256']!=sha(a.seal):raise ValueError('Duplicate or mismatched unit')
  found[seed]=f.parent/'results.json'
 if set(found)!=set(seal['assessment_seeds']):raise ValueError('Missing units')
 refs={seed:json.loads(path.read_text()) for seed,path in found.items()};errors=[];methods=0;calls=0
 for key,rows in data['records'].items():
  context,group=key.split('/');access='restricted' if group=='restricted_12' else 'full';budget=int(group.split('_')[1]);plan=proto['plans'][f'jaxnav/{context}/{access}'];cost=np.asarray(swap_paths(plan['states'])['costs']);base=plan['baseline'];target=plan['targets'];permitted=set(plan['accessible'])
  if len(rows)!=len(found) or {r['seed'] for r in rows}!=set(found):errors.append(f'{key}:scene identities')
  for row in rows:
   seed=row['seed'];archive=refs[seed][context];ref=np.asarray(archive['reference']);net=ref-cost;oracle=max(net[target])
   for name,x in row['methods'].items():
    methods+=1;i=x['selected'];qs=x['queries'];calls+=len(qs)
    if i not in target or len(qs)>budget or any(q['index'] not in permitted or abs(q['value']-ref[q['index']])>1e-6 or q['step']!=step for step,q in enumerate(qs)):errors.append(f'{key}/{seed}/{name}:access/budget/query')
    if abs(x['regret']-(oracle-net[i]))>1e-8 or abs(x['gain']-(net[i]-net[base]))>1e-8:errors.append(f'{key}/{seed}/{name}:scores')
    if x['harmful']!=(net[i]-net[base]<-1e-8) or x['abstained']!=(i==base) or x['untested']!=(i not in {q['index'] for q in qs}):errors.append(f'{key}/{seed}/{name}:flags')
    if group=='restricted_12' and name=='cora' and i!=archive['views']['restricted']['decision']['selection']['conditioned']:errors.append(f'{key}/{seed}:archived CORA mismatch')
  for name,stats in data['summary'][key]['methods'].items():
   vals=[r['methods'][name] for r in rows if name in r['methods']]
   if len(vals)!=stats['n'] or abs(np.mean([v['regret'] for v in vals])-stats['mean_regret'])>1e-10:errors.append(f'{key}/{name}:summary mean')
  for name,stats in data['summary'][key]['paired_cora_minus'].items():
   vals=[r['methods']['cora']['regret']-r['methods'][name]['regret'] for r in rows if 'cora' in r['methods'] and name in r['methods']];d=np.array(vals)
   if len(vals)!=stats['n'] or abs(d.mean()-stats['mean'])>1e-10 or int((d< -1e-10).sum())!=stats['cora_better'] or int((d>1e-10).sum())!=stats['cora_worse'] or int((abs(d)<=1e-10).sum())!=stats['ties']:errors.append(f'{key}/{name}:paired summary')
 out={'status':'passed' if not errors else 'failed','analysis_sha256':sha(a.analysis),'seal_sha256':sha(a.seal),'scene_count':len(found),'checked_method_records':methods,'checked_queries':calls,'errors':errors,'limitations':['Does not independently re-run external optimizers or solve LPs','Does not establish exchangeability or marginal H3 on every scene','Query backend reuses the conditionally deterministic physical catalogue']};a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out,indent=2));
 if errors:raise SystemExit(1)
if __name__=='__main__':main()

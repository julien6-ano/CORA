#!/usr/bin/env python3
"""Predeclared independent JaxNav C1–C3 report; never modifies selectors."""
from __future__ import annotations
import argparse, itertools, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from cora.reconfiguration.box_reconstruction import affine_box_intervals
from cora.reconfiguration.marginal_h3 import minimax_residual_bounds
from cora.reconfiguration.prospective_jaxnav import swap_paths
from cora.reconfiguration.confirmatory_analysis import paired_regret_bounds,paired_scene_bootstrap
from run_decision_probe_campaign import digest


def rectangles(states):
    m={tuple(s):i for i,s in enumerate(states)}; ans=[]
    for a,b in itertools.combinations(sorted({s[0] for s in states}),2):
      for c,d in itertools.combinations(sorted({s[1] for s in states}),2):
        corners=((a,c),(a,d),(b,c),(b,d))
        if all(z in m for z in corners):ans.append([m[z] for z in corners])
    return ans


def structural_metrics(x,experiments,base):
    n=len(x); m=len(experiments)
    result=affine_box_intervals(x,experiments,np.zeros(m),np.zeros(m),np.zeros(n),1.,baseline=base)
    return [v['bias_amplification'] for v in result['intervals']]


def intervals(selection):
    return {i['target']:i for i in selection['intervals']}


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seal',required=True,type=Path);p.add_argument('--units',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
 if a.output.exists():raise ValueError('Refusing overwrite')
 root=Path(__file__).resolve().parents[1];seal=json.loads(a.seal.read_text()); protocol=json.loads((root/seal['protocol']).read_text())
 
 if digest(Path(__file__))!=seal.get('primary_analysis_sha256'):raise ValueError('Primary analysis differs from final seal')
 if digest(root/seal['protocol'])!=seal.get('protocol_sha256'):raise ValueError('Final protocol differs from seal')
 if digest(root/'scripts/freeze_jaxnav_deep_campaign.py')!=seal.get('deep_freezer_sha256'):raise ValueError('Final freezer differs from seal')
 if digest(root/'src/cora/reconfiguration/confirmatory_analysis.py')!=seal['source_hashes']['src/cora/reconfiguration/confirmatory_analysis.py']:raise ValueError('Statistical dependency differs from final seal')
 expected=set(seal['assessment_seeds']);found={}
 for status in a.units.rglob('status.json'):
    s=json.loads(status.read_text());seed=s.get('seed')
    if seed not in expected or seed in found or s.get('status')!='complete' or s.get('seal_sha256')!=digest(a.seal):raise ValueError('Incorrect unit')
    manifest=json.loads((status.parent/'manifest.json').read_text())
    for name,h in manifest['files'].items():
      f=(status.parent/name).resolve()
      if not f.is_relative_to(status.parent.resolve()) or digest(f)!=h:raise ValueError('Artifact corrupt')
    found[seed]=status.parent
 if set(found)!=expected:raise ValueError('Incomplete final seeds')
 groups=defaultdict(list); structure={}; contrast_specs={}
 for context in ('isolated','shared'):
  plan=protocol['plans'][f'jaxnav/{context}/restricted']; states=plan['states']; contrast_specs[context]=rectangles(states)
  for access in ('full','restricted'):
   plan=protocol['plans'][f'jaxnav/{context}/{access}'];x=np.asarray(plan['features'],float)
   for design in ('rank_repeat','breadth','decision'):
    counts=np.asarray(plan['plan'][design]);amps=structural_metrics(x,np.flatnonzero(counts),plan['baseline']);structure[f'{context}/{access}/{design}']={'identifiable':sum(v is not None for v in amps),'total_targets':len(amps),'amplification_l1':amps}
 for seed in seal['assessment_seeds']:
  data=json.loads((found[seed]/'results.json').read_text())
  for context in ('isolated','shared'):
   ref=np.asarray(data[context]['reference'],float);plan=protocol['plans'][f'jaxnav/{context}/restricted'];x=np.asarray(plan['features'],float);base=plan['baseline'];cost=np.asarray(swap_paths(plan['states'])['costs']);gain=ref-ref[base]-cost;gain[base]=0
   h3=minimax_residual_bounds(x,ref,np.zeros(len(ref)));eta=seal['calibration_bounds'][context]['threshold']
   contrasts=[float(ref[i]-ref[j]-ref[k]+ref[l]) for i,j,k,l in contrast_specs[context]];nonzero=any(abs(v)>1e-5 for v in contrasts)
   for access in ('full','restricted'):
    designs=data[context]['views'][access]
    for design,row in designs.items():
     sel=row['selection']; ints=intervals(sel);finite={i:z for i,z in ints.items() if z.get('lower') is not None and z.get('upper') is not None}; covered=[z['lower']-1e-7<=gain[i]<=z['upper']+1e-7 for i,z in finite.items()]
     selected=sel['conditioned'];selected_row=ints.get(selected,{});tested=row['experiments'];test_upper=[ints[i].get('upper') for i in tested if i in ints and ints[i].get('upper') is not None]
     positive=(selected_row['lower']>1e-8) if selected_row.get('lower') is not None else None
     better_tested=positive and len(test_upper)==len(tested) and selected_row['lower']>max(test_upper)+1e-8
     rec={'seed':seed,'reference':ref.tolist(),'costs':cost.tolist(),'selected':{k:v['selected'] for k,v in row['scores'].items()},
       'regret':{k:v['regret_reference_point'] for k,v in row['scores'].items()},'gain':float(gain[selected]),'untested':selected not in tested,'abstained':selected==base,'harmful':bool(gain[selected]<-1e-8),
       'model_status':sel['conditioned_status'],'finite_targets':len(finite),'intervals':{str(i):[z['lower'],z['upper']] for i,z in finite.items()},'simultaneous_coverage':bool(all(covered)) if covered else None,'fraction_covered_finite':float(np.mean(covered)) if covered else None,
       'h3_minimax_residual_lower':h3['lower'],'h3_minimax_residual_upper':h3['upper'],'h3_diagnostic':'satisfied' if h3['upper']<=eta else ('violated' if h3['lower']>eta else 'numerically_uncertain'),
       'interaction_contrasts':contrasts,'interaction_nonzero':nonzero,'positive_lcb':positive,'lcb_better_tested_upper':better_tested}
     groups[f'{context}/{access}/{design}'].append(rec)
 summary={}
 for key,rows in groups.items():
  cnt=Counter(r['h3_diagnostic'] for r in rows); widths=[u-l for r in rows for l,u in r['intervals'].values()]
  native=[r for r in rows if r['interaction_nonzero']]; favorable=[r for r in native if r['untested'] and r['positive_lcb']]
  out={'n':len(rows),'mean_finite_targets':float(np.mean([r['finite_targets'] for r in rows])),'mean_width_all_finite':float(np.mean(widths)) if widths else None,
       'simultaneous_finite_coverage':sum(r['simultaneous_coverage'] is True for r in rows),'scenes_with_finite_intervals':sum(r['simultaneous_coverage'] is not None for r in rows),'h3_diagnostic_counts':dict(cnt),'model_status_counts':dict(Counter(r['model_status'] for r in rows)),
       'interaction_nonzero':len(native),'untested_selected':sum(r['untested'] for r in rows),'abstentions':sum(r['abstained'] for r in rows),'harmful_decisions':sum(r['harmful'] for r in rows),
       'interaction_untested_positive_lcb':len(favorable),'interaction_untested_lcb_above_all_tested_ucb':sum(r['lcb_better_tested_upper'] for r in favorable),
       'interaction_untested_positive_lcb_h3_satisfied_diagnostic':sum(r['h3_diagnostic']=='satisfied' for r in favorable),
       'mean_regrets':{k:float(np.mean([r['regret'][k] for r in rows])) for k in ('conditioned','best_observed','point_estimate','status_quo')}}
  if key.endswith('/restricted/decision'):
   lo=np.array([r['reference'] for r in rows]);cost=np.array([r['costs'] for r in rows]);s=np.array([r['selected']['conditioned'] for r in rows]);out['primary_comparisons']={}
   for i,comp in enumerate(('best_observed','point_estimate')):
    other=np.array([r['selected'][comp] for r in rows]);dl,du=paired_regret_bounds(lo,lo,cost,s,other)
    out['primary_comparisons'][f'conditioned_minus_{comp}']=paired_scene_bootstrap(dl,du,family_size=8,seed=27910324+i,repetitions=10000,alpha_scene=.04,alpha_reference=.01)
  summary[key]=out
 # Compare widths on exactly the common finite targets and paired scenes.
 common={}
 for c in ('isolated','shared'):
  for access in ('full','restricted'):
   aa=groups[f'{c}/{access}/rank_repeat'];bb=groups[f'{c}/{access}/decision'];diff=[]
   for l,r in zip(aa,bb):
    for t in l['intervals'].keys() & r['intervals'].keys():
     l1,u1=l['intervals'][t];l2,u2=r['intervals'][t];diff.append((u2-l2)-(u1-l1))
   common[f'{c}/{access}']={'n_paired_target_scenes':len(diff),'mean_decision_minus_rank_width':float(np.mean(diff)) if diff else None}
 out={'scope':'predeclared JaxNav independent final; exact deterministic conditional scene reference; marginal H3 only under exchangeability, never conditional on interaction subgroup','seal_sha256':digest(a.seal),'family_size':8,'interaction_rectangles':contrast_specs,'structural_metrics':structure,'summary':summary,'paired_common_width':common,'records':groups}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(summary,indent=2))

if __name__=='__main__':main()

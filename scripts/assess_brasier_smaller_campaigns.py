#!/usr/bin/env python3
"""Explore *planning* implications of smaller fixed BRASIER cohorts; no final inference."""
import argparse,json,math
from pathlib import Path
Z=1.959963984540054

def assess(feasibility,audit):
 resources=feasibility['resources'];available=resources['available_final_core_hours']; n=feasibility['noise']['target_episodes']
 contexts=('forecast_day','open_season');times=[]
 for c in contexts:
  value=audit['summaries'].get(c,{}).get(str(n))
  if not value or value['territories']!=4:return {'status':'pending: four pilot territories per context at target prefix required'}
  times.append(value['median_wall_seconds'])
 out=[]
 for calibration in (24,25,40,80):
  for final in (25,50,100,200):
   cost=1.5*((final*48+calibration*36)/47)*sum(times)/3600
   rank=math.ceil((calibration+1)*(1-.04)-1e-12)
   rcal=math.sqrt(math.log(2*36*calibration/.01)/(2*n))
   rfinal=math.sqrt(math.log(2*36*final/.01)/(2*n))
   ci_half=Z/(2*math.sqrt(final+Z*Z))
   out.append({'calibration_per_context':calibration,'final_per_context':final,'conformal_rank':rank,
        'estimated_core_hours_with_50_percent_margin':cost,'fits_current_budget':cost<=available,
        'calibration_nonpaired_hoeffding_radius':rcal,'final_reference_simultaneous_radius':rfinal,
        'maximal_wilson_95pct_half_width_for_independent_scene_proportion':ci_half})
 return {'status':'development planning projections only',
   'available_final_core_hours':available,'target_episodes_per_organization':n,
   'median_territory_wall_seconds_by_context':dict(zip(contexts,times)),
   'decision_paired_bernstein_radius_floor':feasibility['noise']['bernstein_radius_floor_even_zero_variance'],
   'illustrative_signal_scale':feasibility['noise']['illustrative_signal_scale'],
   'assumptions':['α=.04 conformal, α=.01 simultaneous calibration references, α=.04 decision noise, α=.01 simultaneous final references, separately per context.',
                  'Calibrated H3 bound is marginal under scene exchangeability, not per-scene.',
                  'Cost scales pilot 47 organizations to 48 per final and 36 per calibration territory, plus 50%; excludes orchestration, replay and other campaigns.',
                  'Wilson width is an illustration of rate precision, not a power analysis or a prespecified scientific criterion.',
                  'Bounds at 0.003 illustrative scale do not preclude larger effects or alternative valid methods.',
                  'Reference variance, effect size, empirical H3 coverage and power are not known for a new independent cohort.'],
   'scenarios':out}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--feasibility',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 r=assess(json.loads(a.feasibility.read_text()),json.loads(a.audit.read_text()));a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps(r,indent=2,allow_nan=False))

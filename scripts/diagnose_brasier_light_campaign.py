#!/usr/bin/env python3
"""Prove structural limits of the proposed 48-observation/64-reference fallback."""
import argparse,json,math,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
PLAN=ROOT/'configs/decision_probe_plans_v2.json'


def diagnostic():
 p=json.loads(PLAN.read_text());row=[]
 for context in ('forecast_day','open_season'):
  for access in ('full','restricted'):
   spec=p['plans'][f'brasier/{context}/{access}'];x=np.asarray(spec['features'],float);base=spec['baseline']
   for name in ('rank_repeat','breadth','decision'):
    counts=np.asarray(spec['plan'][name]);ids=np.flatnonzero(counts);n=int(counts[ids].min());family=len(spec['accessible'])
    if n not in (4,6) or counts.sum()!=48 or np.any(counts[ids]!=n):raise ValueError('Frozen fallback plan changed')
    noise=math.sqrt(math.log(2*family/.04)/(2*n));design=x[ids];rank=np.linalg.matrix_rank(design)
    identifiable=sum(np.linalg.matrix_rank(np.vstack([design,x[t]-x[base]]))==rank for t in spec['targets'])
    row.append({'context':context,'access':access,'plan':name,'min_observation_count':n,'noise_radius':noise,
                'all_observation_intervals_contain_constant_half':noise>=.5,
                'best_observed_nonbaseline_net_upper_bound':1.-2*noise,
                'identifiable_target_count':int(identifiable),'target_count':len(spec['targets']),
                'minimum_width_nonbaseline_identifiable':2*(noise-.5)})
 cal=math.sqrt(math.log(2*36*80/.01)/(2*64));test=math.sqrt(math.log(2*36*200/.01)/(2*64))
 return {'proposal':'48 observation episodes / method, 64 reference episodes / organization, 80 calibration scenes and 200 final scenes per context',
   'status':'not executed; prospective seeds not generated or frozen',
   'assumptions':['Returns lie in [0,1], design features include an intercept, six-by-six complete catalogue is fixed.',
                  'Identified-set selection uses same unconstrained box and nonnegative H3 bound; tie favors status quo.',
                  'Best-observed comparator uses separate Hoeffding boxes, not an alternative paired bound.',
                  'H3 uses nonpaired equal-width Hoeffding references: α=0.01/(80×36) calibration, α=0.01/(200×36) evaluation, simultaneous over all 200 final scenes and 36 organizations per context.',
                  'Calibration requires finite upper-score bounds and same sample size for all 36 organizations; references at test are independent.'],
   'views':row,'h3':{'minimum_calibrated_eta':cal,'evaluation_reference_radius':test,
                  'largest_possible_lower_score':max(0.,.5-test),
                  'violation_can_ever_be_classified':max(0.,.5-test)>cal},
   'proof':{'selection':'All boxes contain 0.5. The constant catalogue is additive and feasible for every η ≥ 0, so no target has strictly positive lower net gain; the tie rule returns status quo.',
            'best_observed':'Every empirical difference is at most 1; subtracting two radii ≥0.787 makes every nonbaseline lower net gain negative.',
            'width':'An additive indicator for a differing block can take values 0.5±(radius−0.5) while all catalogue values remain within every box, yielding at least twice that difference in every nonbaseline gain interval.',
            'h3':'With equal calibration radii r_cal, every minimax upper score is r_cal plus a nonnegative point score, hence η≥r_cal. At evaluation, a constant additive value 0.5 and box radius r_test yield a lower score at most max(0,0.5−r_test). Since this is less than η, violation cannot be classified.'},
   'conclusion':'Do not allocate compute for this specific fallback: ranks and cautious choices are predetermined, H3 violation cannot be classified, and identifiable nonbaseline intervals are necessarily very wide. Some exact widths and covered-versus-uncertain outcomes can vary; this is not a theorem about alternative bounds or bigger budgets.',
   'input_sha256':hashlib.sha256(PLAN.read_bytes()).hexdigest()}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();d=diagnostic();a.output.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');print(json.dumps(d,indent=2,allow_nan=False))

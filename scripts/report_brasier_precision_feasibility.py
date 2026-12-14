#!/usr/bin/env python3
"""Diagnostic for the planned BRASIER campaign; never submits jobs or picks a final effect."""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_RULE=ROOT/'configs/brasier_feasibility_rule_20261205.json'


def assess(rule, audit, available_core_hours, available_bytes):
    if available_core_hours < 0 or available_bytes < 0:raise ValueError('Available resources must be nonnegative')
    n=rule['episodes_per_organization']; m=rule['noise_contrasts']; delta=rule['decision_noise_failure_probability']
    if n<2 or m<1 or not 0<delta<1:raise ValueError('Invalid sample count, family or failure probability')
    radius_min=14*math.log(4*m/delta)/(3*(n-1))
    illustrative=rule['illustrative_signal_scale']
    n_zero=math.ceil(1+14*math.log(4*m/delta)/(3*illustrative))
    cm=rule['calibration_contrasts']; calibration=rule['calibration_scenes_per_context']
    # The 1% reference failure budget covers all 80 calibration scenes in
    # each context; contexts are separate marginal claims, not a joint one.
    cd=rule['calibration_reference_failure_probability']/calibration
    calibration_min=14*math.log(4*cm/cd)/(3*(n-1))
    nominal=rule['assessment_scenes_per_context']
    reference=rule['assessment_reference_organizations']; observations=rule['decision_organizations']
    c_orgs=rule['calibration_organizations']; p_orgs=rule['pilot_observation_organizations']+rule['pilot_reference_organizations']
    numerator=nominal*(reference+observations)+calibration*c_orgs
    bytes_min=rule['budget_multiplier']*len(rule['contexts'])*numerator*n*8
    at_n={}; fallback={}; per_context={}
    for context in rule['contexts']:
        prefix_groups=audit['summaries'].get(context,{})
        if str(n) in prefix_groups and prefix_groups[str(n)]['territories']==4:
            report=prefix_groups[str(n)];at_n[context]=report['median_wall_seconds']
        else:
            fallback[context]=sorted(int(k) for k,v in prefix_groups.items() if v['territories']==4)
        per_context[context]={'available_pilot_prefixes':sorted(int(k) for k in prefix_groups),
                              'at_target':prefix_groups.get(str(n))}
    estimate=None
    if len(at_n)==len(rule['contexts']):
        estimate=rule['budget_multiplier']*(numerator/p_orgs)*sum(at_n.values())/3600
    return {'status':'development feasibility diagnostic; not confirmatory',
       'noise':{'target_episodes':n,'simultaneous_decision_contrasts':m,'decision_noise_alpha':delta,
                'bernstein_radius_floor_even_zero_variance':radius_min,
                'zero_variance_episodes_needed_for_illustrative_signal':n_zero,
                'calibration_reference_radius_floor_at_target':calibration_min,
                'calibration_alpha_per_scene':cd,
                'calibration_alpha_note':'1% union bound over 80 calibration scenes within each context; no simultaneous guarantee across contexts',
                'illustrative_signal_scale':illustrative,
                'floor_exceeds_illustrative_scale':radius_min>illustrative,
                'interpretation':'This specific interval cannot achieve a radius of 0.003 even with zero variance; it may still certify a sufficiently large observed gain. The scale is neither a meaningful-effect threshold nor a power calculation.'},
       'resources':{'available_final_core_hours':available_core_hours,'available_personal_storage_bytes':available_bytes,
                    'target_4096_measured_contexts':sorted(at_n),'incomplete_target_contexts':fallback,
                    'estimated_full_campaign_core_hours_with_50_percent_margin':estimate,
                    'cost_with_margin_exceeds_available':None if estimate is None else estimate>available_core_hours,
                    'minimum_float64_array_bytes_with_50_percent_margin':bytes_min,
                    'minimum_arrays_exceed_available':bytes_min>available_bytes,
                    'resource_caveat':rule['cost_note']+' '+rule['storage_note']},
       'confirmatory_c3':{'precision_at_illustrative_scale_with_current_bound':'radius at most 0.003 cannot be achieved at 4096, even with zero variance',
                          'full_campaign_resources':'pending target-prefix measurements' if estimate is None else ('exceeds measured remaining core-hour budget' if estimate>available_core_hours else 'estimated cost fits budget; power, H3 and other costs remain unestablished'),
                          'general_conclusion':'No conclusion about all signals, alternative methods, or power; a prespecified practically relevant effect and confidence-interval precision are still required.'},
       'pilot_by_context':per_context,
       'recommendation':'If the 4096-episode precision or full-cost criterion fails, restrict BRASIER to C1 and conditional C2 / C3 limitations; no confirmatory C3 gain claim or final cohort until a suitable protocol and budget are independently frozen.'}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--audit',type=Path,required=True)
    ap.add_argument('--available-core-hours',type=float,required=True);ap.add_argument('--available-bytes',type=int,required=True)
    ap.add_argument('--rule',type=Path,default=DEFAULT_RULE);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    r=json.loads(a.rule.read_text());d=json.loads(a.audit.read_text());result=assess(r,d,a.available_core_hours,a.available_bytes)
    result['input_sha256']={'rule':hashlib.sha256(a.rule.read_bytes()).hexdigest(),'audit':hashlib.sha256(a.audit.read_bytes()).hexdigest()}
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()

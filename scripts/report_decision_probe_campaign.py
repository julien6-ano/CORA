#!/usr/bin/env python3
"""Verify all assessment units and report predeclared paired contrasts.

Inputs are complete per-domain/per-seed units. No test filters unfavorable
results. Bootstrap resamples scenes (not episodes) and uses the family in the
frozen seal. The BRASIER finite-reference uncertainty is not propagated.
"""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
import numpy as np

from run_decision_probe_campaign import digest, METHODS


def summarize(rows,seed,resamples,family):
    groups=defaultdict(list)
    for unit in rows:
        domain=unit['domain']; identity=unit['seed']
        for context,record in unit['results'].items():
            for access,plans in record['views'].items():
                groups[(domain,context,access)].append((identity,plans))
    rng=np.random.default_rng(seed); summaries={}
    for key,group in sorted(groups.items()):
        group.sort(key=lambda x:x[0]); n=len(group)
        plans={}
        for method in METHODS:
            vals=[x[1][method] for x in group]
            for v in vals:
                if sum(v['counts']) != v['budget']:
                    raise ValueError('Actual plan counts do not match frozen budget')
            def avg(path):
                return float(np.mean([path(v) for v in vals]))
            scores=[v['scores']['conditioned'] for v in vals]
            widths=[]
            for v in vals:
                interval_widths=[r['upper']-r['lower'] for r in v['selection']['intervals']
                                 if r.get('lower') is not None and r.get('upper') is not None]
                if interval_widths: widths.append(float(np.mean(interval_widths)))
            plans[method]={'n':n, 'budget_per_method':vals[0]['budget'],
                'mean_finite_targets':avg(lambda v:v['selection']['finite_targets']),
                'mean_finite_interval_width':float(np.mean(widths)) if widths else None,
                'scenes_with_finite_intervals':len(widths),
                'model_statuses':dict(Counter(v['selection']['conditioned_status'] for v in vals)),
                'mean_regret_reference_point':avg(lambda v:v['scores']['conditioned']['regret_reference_point']),
                'mean_gain_reference_point':avg(lambda v:v['scores']['conditioned']['gain_reference_point']),
                'untested':sum(v['untested'] for v in scores),
                'abstained':sum(v['abstained'] for v in scores),
                'harm_reference_classes':dict(Counter(v['harm_reference_class'] for v in scores)),
                'mean_regrets_by_baseline':{baseline:avg(lambda v:v['scores'][baseline]['regret_reference_point'])
                    for baseline in ('affine','best_observed','best_observed_mean','point_estimate','status_quo')}}
        differences=np.array([p['decision']['scores']['conditioned']['regret_reference_point']-
                              p['rank_repeat']['scores']['conditioned']['regret_reference_point'] for _,p in group])
        boot=differences[rng.integers(0,n,(resamples,n))].mean(axis=1)
        alpha=.05/family
        primary={'mean':float(np.mean(differences)),
                 'nominal_95_ci':np.quantile(boot,[.025,.975]).tolist(),
                 'bonferroni_family_adjusted_ci':np.quantile(boot,[alpha/2,1-alpha/2]).tolist(),
                 'zero_empirical_variation':bool(np.ptp(differences)==0)} if key[0]=='jaxnav' else None
        summaries['/'.join(key)]={'n_independent_scene_seeds':n,'plans':plans,
            'primary_decision_minus_rank_repeat_regret':primary,
            'brasier_no_primary_c3_reason':'Wide observation boxes contain a constant model; all conservative selections necessarily abstain.' if key[0]=='brasier' else None}
    return summaries


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seal',required=True,type=Path);p.add_argument('--units',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Refusing to overwrite report')
    seal=json.loads(a.seal.read_text())
    if digest(Path(__file__))!=seal['analysis_sha256']:
        raise ValueError('Analysis script differs from prespecified seal')
    expected={(domain,seed) for domain,seeds in seal['assessment_seeds_by_domain'].items() for seed in seeds}
    rows=[]; seen=set(); failures=[]
    for status_file in sorted(a.units.rglob('status.json')):
        status=json.loads(status_file.read_text())
        identity=(status.get('domain'),status.get('seed'))
        if identity not in expected:continue
        if identity in seen:raise ValueError('Duplicate final unit: '+str(identity))
        seen.add(identity)
        if (status.get('status')!='complete' or status.get('source_integrity_after_execution')!='verified'
            or status.get('seal_sha256')!=digest(a.seal)):
            failures.append({'unit':identity,'status':status});continue
        root=status_file.parent; manifest=json.loads((root/'manifest.json').read_text())
        for name,expected_hash in manifest['files'].items():
            if digest(root/name)!=expected_hash:raise ValueError('Corrupt unit output: '+str(root/name))
        rows.append({'domain':identity[0],'seed':identity[1],'results':json.loads((root/'results.json').read_text())})
    missing=sorted(expected-seen)
    if failures or missing:
        raise ValueError(f'Cannot report incomplete campaign; failed={failures}; missing={missing}')
    config=seal['primary_analysis']
    result={'stage':'independent assessment','seal_sha256':digest(a.seal),
            'physical_views':len(rows)*2*2,'unit_count':len(rows),
            'interpretation':'H3 remains assumed; BRASIER finite-MC reference uncertainty is not fully included in bootstrap. Zero variation does not establish equivalence.',
            'family_size':4,'resamples':config['resamples'],
            'groups':summarize(rows,config['random_seed'],config['resamples'],4)}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'report':str(a.output),'sha256':digest(a.output),'groups':len(result['groups'])}))

if __name__=='__main__':main()

#!/usr/bin/env python3
"""Run fixed probe designs on fresh native JaxNav or BRASIER scenes.

Input protocol and source seal must be frozen before any execution. BRASIER
reference episodes use separate keys; JaxNav is deterministic and physically
records the full catalogue. All numbers include actual acquisition costs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np
from cora.reconfiguration.identified_set import identified_intervals
from cora.reconfiguration.box_reconstruction import affine_box_intervals
from cora.reconfiguration.physical import hoeffding_radius
from cora.reconfiguration.prospective_brasier import partition_seeds

ROOT=Path(__file__).resolve().parents[1]
METHODS=('rank_repeat','breadth','decision')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    paths=[Path(__file__).resolve(), ROOT/'configs/decision_probe_plans_v2.json',
           ROOT/'scripts/generate_icaps_conditioned_values.py', ROOT/'scripts/run_jaxnav_probe_rollouts.py',
           ROOT/'scripts/freeze_decision_probe_execution.py', ROOT/'pyproject.toml',
           ROOT/'requirements-lock.txt',ROOT/'third_party/brasier/pyproject.toml']
    for folder in ('src/cora','third_party/JaxMARL/jaxmarl','third_party/brasier/src'):
        paths.extend((ROOT/folder).rglob('*.py'))
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(set(paths))}


def validate_plan(plan, states, features, accessible, targets, baseline):
    if (states != plan['states'] or not np.array_equal(features,np.asarray(plan['features']))
        or list(accessible) != plan['accessible'] or list(targets) != plan['targets']
        or int(baseline) != plan['baseline']):
        raise ValueError('Assessment catalogue/access differs from frozen plan')
    for name in METHODS:
        counts=np.asarray(plan['plan'][name])
        if counts.shape!=(len(states),) or counts.sum()!=plan['plan']['equal_budget']:
            raise ValueError('Plan budget mismatch')
        if np.any(counts < 0) or not np.issubdtype(counts.dtype,np.integer) or counts[baseline]<1:
            raise ValueError('Invalid counts or unobserved baseline')
        if not set(np.flatnonzero(counts))<=set(accessible):
            raise ValueError('Plan uses inaccessible observation')


def choose(features, experiments, means, radii, costs, baseline, targets, eta):
    """Selectors never receive the reference bank or other plans' observations."""
    means=np.asarray(means); radii=np.asarray(radii)
    projection=identified_intervals(features,experiments,means-radii,means+radii,
        costs,baseline=baseline,targets=targets,structural_bound=eta,assumptions_established=False)
    affine=affine_box_intervals(features,experiments,means,radii,costs,eta,
                                baseline=baseline,targets=targets)
    e=list(experiments); b=e.index(baseline)
    observed=[]; observed_mean=[]
    for k,i in enumerate(e):
        if i not in targets: continue
        diff=0. if i==baseline else means[k]-means[b]-costs[i]
        observed.append((0. if i==baseline else diff-radii[k]-radii[b],i))
        observed_mean.append((diff,i))
    def argmax(items):
        best=max(x[0] for x in items)
        if any(i==baseline and v>=best-1e-8 for v,i in items): return int(baseline)
        return int(min(i for v,i in items if v>=best-1e-8))
    points=[(r['center'],r['target']) for r in affine['intervals'] if r['identifiable']]
    return {'conditioned':projection['suggested_index'],
            'affine':affine['suggested_index'] if projection['status'] not in ('inconsistent_model','numerical_failure') else int(baseline),
            'best_observed':argmax(observed),'best_observed_mean':argmax(observed_mean),
            'point_estimate':argmax(points),'status_quo':int(baseline),
            'conditioned_status':projection['status'],
            'finite_targets':sum(r.get('lower') is not None for r in projection['intervals']),
            'intervals':projection['intervals'],'authorized':False}


def score(selection, experiments, reference, reference_radii, costs, baseline, targets):
    reference=np.asarray(reference); costs=np.asarray(costs); net=reference-costs
    best=max(net[targets]); rr=np.asarray(reference_radii)
    result={}
    for name in ('conditioned','affine','best_observed','best_observed_mean','point_estimate','status_quo'):
        i=selection[name]; gain=net[i]-reference[baseline]
        scale=0. if i==baseline else rr[i]+rr[baseline]
        result[name]={'selected':i,'untested':i not in experiments,'abstained':i==baseline,
            'gain_reference_point':float(gain),'regret_reference_point':float(best-net[i]),
            'gain_reference_interval':[float(gain-scale),float(gain+scale)],
            'harm_reference_class':'harmful' if gain+scale < -1e-8 else ('not_harmful' if gain-scale >= -1e-8 else 'uncertain')}
    return result


def evaluate_views(seal, domain, context, seed, public, bank, reference, ref_radii):
    outputs={}
    for access in ('full','restricted'):
        plan=seal['plans'][f'{domain}/{context}/{access}']
        validate_plan(plan,public['states'],public['features'],plan['accessible'],public['targets'],public['baseline'])
        # Public geometry must agree with the domain's actual accessibility rule.
        if domain=='brasier':
            hidden={(1,1),(2,2)} if access=='restricted' else set()
        else:
            hidden={(0,1),(1,0)} if access=='restricted' else set()
        actual={i for i,s in enumerate(public['states']) if tuple(s) not in hidden and i in public['targets']}
        if set(plan['accessible']) != actual: raise ValueError('Access rule mismatch')
        outputs[access]={}
        for name in METHODS:
            counts=np.asarray(plan['plan'][name],dtype=int)
            experiments=np.flatnonzero(counts).tolist()
            own_bank=bank[access][name] if access in bank else bank
            y=np.array([np.mean(own_bank[i][:counts[i]]) for i in experiments])
            if domain=='jaxnav':
                rho=np.zeros(len(experiments))
            else:
                rho=np.array([hoeffding_radius(0.,1.,int(counts[i]),seal['delta']/len(plan['accessible'])) for i in experiments])
            selection=choose(public['features'],experiments,y,rho,public['costs'],public['baseline'],public['targets'],plan['eta'])
            # Evaluation/reference is deliberately applied after selection.
            scoring=score(selection,experiments,reference,ref_radii,public['costs'],public['baseline'],public['targets'])
            outputs[access][name]={'counts':counts.tolist(),'experiments':experiments,'means':y.tolist(),'radii':rho.tolist(),
                'budget':int(counts.sum()), 'selection':selection,'scores':scoring}
    return outputs


def jaxnav(seal,seed,out):
    env=os.environ.copy(); env['PYTHONPATH']=os.pathsep.join((str(ROOT/'src'),str(ROOT/'third_party/JaxMARL'),env.get('PYTHONPATH','')))
    cmd=[sys.executable,str(ROOT/'scripts/generate_icaps_conditioned_values.py'),'--output',str(out/'jaxnav_raw'),
         '--blocks','2','--scenes','isolated','shared','--seeds',str(seed),'--batch','4','--horizon',str(seal['horizon']),
         '--gamma',str(seal['jaxnav_gamma']),'--role','pilot']
    with (out/'native.log').open('w') as log:
        subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    from cora.reconfiguration.prospective_jaxnav import scene_from_record
    probe_cmd=[sys.executable,str(ROOT/'scripts/run_jaxnav_probe_rollouts.py'),'--protocol',
               str(ROOT/'configs/decision_probe_plans_v2.json'),'--seed',str(seed),'--output',str(out/'physical_probes.npz')]
    with (out/'native.log').open('a') as log:
        subprocess.run(probe_cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    physical=np.load(out/'physical_probes.npz',allow_pickle=False)
    results={}
    for context in ('isolated','shared'):
        scene=scene_from_record(out/'jaxnav_raw'/f'{context}_2'/f'seed_{seed}',access='full',prefix=8,
                                structural_bound=seal['plans'][f'jaxnav/{context}/full']['eta'])
        ref=np.asarray(scene['reference_means'])
        public={k:scene[k] for k in ('states','features','targets','costs','baseline')}
        public['costs']=[float('inf') if x is None else x for x in public['costs']]
        bank={}
        for access in ('full','restricted'):
            bank[access]={}
            for method in METHODS:
                prefix=f'{context}__{access}__{method}'
                indices=physical[prefix+'__indices']; values=physical[prefix+'__returns']
                if not np.allclose(values,ref[indices],atol=1e-6,rtol=0):
                    raise ValueError('Physical deterministic probes disagree with reference')
                bank[access][method]={int(i):values[indices==i] for i in np.unique(indices)}
        results[context]={'views':evaluate_views(seal,'jaxnav',context,seed,public,bank,ref,np.zeros(len(ref))),
                          'reference':ref.tolist(), 'physical_reference_rollouts':len(ref),'physical_observation_rollouts':72,
                          'actual_study_rollouts_note':'12 physical calls for each plan and access; full catalogue reference separate; repeated calls are deterministic'}
    return results


def brasier(seal,seed,out):
    import jax
    import jax.numpy as jnp
    from cora.reconfiguration.physical import NativeAdapter,load_brasier
    load_brasier()
    from brasier.organization import make_evaluator
    results={}
    for context in ('forecast_day','open_season'):
        profile={'domain':'brasier','context':context,'controller':'scripted_fixed'}
        config={'gamma':1.,'horizon':{'brasier':seal['horizon']},'edit_cost':.25,'chunk_steps':seal['horizon']}
        adapter=NativeAdapter(profile,config,seed)
        public={'states':[[int(v) for v in state] for state in adapter.states],
                'features':adapter.features.tolist(),'targets':list(adapter.targets),
                'costs':[float(v) for v in adapter.costs],'baseline':int(adapter.baseline)}
        for access in ('full','restricted'):
            plan=seal['plans'][f'brasier/{context}/{access}']
            validate_plan(plan,public['states'],public['features'],plan['accessible'],public['targets'],public['baseline'])
        nref=seal['brasier_reference_repetitions']
        seeds=partition_seeds(seed,context,{'calibration':1,'observations':6,'reference':nref})
        evaluator=make_evaluator(adapter.env,policy=adapter.policy,steps=seal['horizon'])
        def measure(indices,keys):
            keys=jax.vmap(jax.random.PRNGKey)(jnp.asarray(keys,dtype=jnp.uint32))
            values=evaluator(adapter.assignments[indices],keys,chunk=1,key_chunk=1)
            raw=np.asarray(values['return'],dtype=float)
            value=(raw-adapter.low)/(adapter.high-adapter.low)
            if not np.isfinite(value).all() or np.any((value < -1e-7)|(value > 1+1e-7)):
                raise ValueError('Outside declared return support')
            return value
        bank={}; archive={}; physical_observations=0
        for access in ('full','restricted'):
            bank[access]={}
            for method in METHODS:
                counts=np.asarray(seal['plans'][f'brasier/{context}/{access}']['plan'][method])
                ids=np.flatnonzero(counts).tolist()
                active_counts=counts[ids]
                if len(set(active_counts.tolist())) != 1:
                    raise ValueError('This simulator runner requires equal counts within each plan')
                repeats=int(active_counts[0])
                observations=measure(ids,seeds['observations'][:repeats])
                bank[access][method]={i:observations[j] for j,i in enumerate(ids)}
                prefix=f'{access}__{method}'
                archive[prefix+'__indices']=np.asarray(ids,dtype=np.int32)
                archive[prefix+'__returns']=observations
                physical_observations+=len(ids)*repeats
        reference=measure(list(range(len(adapter.states))),seeds['reference'])
        ref_means=reference.mean(axis=1)
        rr=hoeffding_radius(0.,1.,nref,seal['delta']/len(adapter.states))
        views=evaluate_views(seal,'brasier',context,seed,public,bank,ref_means,np.full(len(ref_means),rr))
        archive.update(reference=reference,observation_seeds=np.asarray(seeds['observations']),reference_seeds=np.asarray(seeds['reference']))
        np.savez_compressed(out/f'{context}_banks.npz',**archive)
        results[context]={'views':views,'reference_means':ref_means.tolist(),'reference_radius':rr,
                          'physical_observation_episodes':physical_observations,
                          'physical_reference_episodes':len(adapter.states)*nref,
                          'actual_study_cost_note':'48 physical calls for each plan and access; common random keys paired; independent oracle charged separately'}
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seal',required=True,type=Path);p.add_argument('--stage',choices=('resource_pilot','assessment'),required=True)
    p.add_argument('--domain',choices=('jaxnav','brasier'),required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    control=json.loads(args.seal.read_text()); frozen=Path(control['protocol'])
    if not frozen.is_absolute():frozen=ROOT/frozen
    if digest(frozen)!=control['protocol_sha256'] or source_hashes()!=control['source_hashes']:
        raise ValueError('Frozen protocol or scientific sources changed')
    seal=json.loads(frozen.read_text())
    allowed=seal['pilot_seeds'] if args.stage=='resource_pilot' else control.get('assessment_seeds',[])
    if args.seed not in allowed: raise ValueError('Seed not frozen for this stage')
    if args.output.exists(): raise ValueError('Refusing to overwrite an existing unit')
    args.output.mkdir(parents=True)
    started=time.monotonic(); cpu=time.process_time()
    record={'stage':args.stage,'domain':args.domain,'seed':args.seed,'protocol_sha256':digest(frozen),
            'seal_sha256':digest(args.seal),'created_utc':datetime.now(timezone.utc).isoformat(),
            'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'status':'running'}
    (args.output/'status.json').write_text(json.dumps(record,indent=2)+'\n')
    try:
        data=jaxnav(seal,args.seed,args.output) if args.domain=='jaxnav' else brasier(seal,args.seed,args.output)
        if digest(frozen)!=control['protocol_sha256'] or source_hashes()!=control['source_hashes']:
            raise ValueError('Frozen protocol or scientific sources changed during execution')
        record['source_integrity_after_execution']='verified'
        (args.output/'results.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
        record.update(status='complete',wall_seconds=time.monotonic()-started,cpu_seconds=time.process_time()-cpu,
                      max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      max_child_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                      child_cpu_seconds=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        files={str(f.relative_to(args.output)):digest(f) for f in args.output.rglob('*') if f.is_file() and f.name not in ('status.json','manifest.json')}
        (args.output/'manifest.json').write_text(json.dumps({'files':files},indent=2)+'\n')
        (args.output/'status.json').write_text(json.dumps(record,indent=2)+'\n')
    except BaseException as exc:
        record.update(status='failed',error=repr(exc),wall_seconds=time.monotonic()-started)
        (args.output/'status.json').write_text(json.dumps(record,indent=2)+'\n')
        raise
    print(json.dumps(record),flush=True)

if __name__=='__main__':main()

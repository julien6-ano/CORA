#!/usr/bin/env python3
"""Post-hoc, offline baseline replay on the eight development precision pilots.

This never uses evaluation-bank returns for acquisition or selection. Existing
banks contain more physical episodes than any one method is allowed to query.
This is not a prospective or confirmatory study.
"""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
from cora.benchmarks.rage import run_rage
from cora.benchmarks.alieva import run_alieva
from cora.benchmarks.published_baselines import run_published
from cora.benchmarks.problems import PublicProblem
from cora.reconfiguration.physical import NativeAdapter, hoeffding_radius
from run_decision_probe_campaign import choose

ROOT=Path(__file__).resolve().parents[1]
SEEDS={'forecast_day':range(68751000,68751004),'open_season':range(68751004,68751008)}
PILOT=ROOT/'outputs/brasier-precision-prefix-grid5000-20261205'
PER_ORG=256
BUDGET=11*PER_ORG
ALPHA=.05
ETA=.1  # Assumed development value from the earlier pressure pilot, not calibrated.


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encode_states(states):
    states=np.asarray(states,dtype=int)
    if states.shape!=(36,2):raise ValueError('Unexpected BRASIER state catalogue')
    return np.column_stack([states[:,col]==s for col in range(2) for s in range(1,6)]).astype(int)


def public_problem(adapter, experiments, targets):
    bits=encode_states(adapter.states)
    return PublicProblem(name='brasier_exploratory',bits=bits,costs=np.asarray(adapter.costs),
        valid=np.ones(len(bits),dtype=bool),family=((),),noise_scale=.5,policy_version='scripted_fixed',
        design=np.asarray(adapter.features),experiment_indices=tuple(map(int,experiments)),
        decision_indices=tuple(map(int,targets)))


def make_observer(observations, experiment_ids):
    """Independent episode key per query step, bounded to the archived bank."""
    lookup={int(x):j for j,x in enumerate(experiment_ids)}
    observations=np.asarray(observations,dtype=float)
    if observations.ndim!=2 or len(observations)!=len(lookup):raise ValueError('Invalid observation bank')
    def observe(index,step):
        if index not in lookup or not 0<=step<observations.shape[1]:raise ValueError('Forbidden observation')
        return observations[lookup[index],step]
    return observe


def decide(features,costs,baseline,targets,experiments,observations,public):
    """No reference-bank parameter is accepted by the decision layer."""
    obs=np.asarray(observations)
    means=obs[:,:PER_ORG].mean(axis=1)
    radii=np.full(len(experiments),hoeffding_radius(0.,1.,PER_ORG,ALPHA/len(experiments)))
    selectors=choose(features,experiments,means,radii,costs,baseline,targets,ETA)
    choices={k:int(selectors[k]) for k in ('conditioned','best_observed','point_estimate','status_quo')}
    meta={'CORA_H3':f'assumed eta={ETA}; not validated for this scene','CORA_H4':'Hoeffding; bounded [0,1] and independent columns assumed',
          'cora_selected':choices['conditioned'],'status':selectors['conditioned_status'],
          'equal_episodes_per_observed_organization':PER_ORG,'budget':BUDGET}
    config={'ridge':.01,'diagnostic_scale':.5,'validation_noise_proxy':.5,
            'rage_delta':ALPHA,'rage_known_cost_offsets':True}
    for name in ('rage_budgeted','alieva_single_phase','od_linbai','sequential_halving'):
        observe=make_observer(obs,experiments)
        # The latter two can recommend only measurable arms, a material restriction.
        problem=public if name in ('rage_budgeted','alieva_single_phase') else PublicProblem(
            name=public.name,bits=public.bits,costs=public.costs,valid=public.valid,
            family=public.family,noise_scale=public.noise_scale,policy_version=public.policy_version,
            design=public.design,experiment_indices=public.experiment_indices,
            decision_indices=public.experiment_indices)
        decisions,logs=(run_rage(problem,observe,[BUDGET],0,config) if name=='rage_budgeted'
                        else run_alieva(problem,observe,[BUDGET],0,{'alieva_mode':'single_phase_transductive'}) if name=='alieva_single_phase'
                        else run_published(name,problem,observe,[BUDGET],0,config))
        d=decisions[0]
        if len(logs)!=d['queries'] or d['queries']>BUDGET:raise ValueError('Incorrect query accounting')
        if not set(x['index'] for x in logs)<=set(experiments):raise ValueError('Inaccessible arm sampled')
        choices[name]=d['selected_index']
        meta[name]={k:d[k] for k in ('queries','selected_index','phases','wall_seconds','certified')}
        meta[name]['requested_query_counts']={str(i):sum(x['index']==i for x in logs) for i in experiments}
        meta[name]['selected_unobserved']=not any(x['index']==d['selected_index'] for x in logs)
    return choices,meta


def paired_radius(a,b,delta):
    """Empirical Bernstein for two independent-selected bounded returns."""
    diff=np.asarray(a)-np.asarray(b); n=len(diff)
    if n<2 or not 0<delta<1:raise ValueError('Invalid reference interval')
    l=math.log(4/delta)
    return float(np.sqrt(2*np.var(diff,ddof=1)*l/n)+14*l/(3*(n-1)))


def assess(choices,reference,costs,baseline,targets,experiments):
    reference=np.asarray(reference);costs=np.asarray(costs)
    if reference.shape!=(36,4096) or np.any((reference<0)|(reference>1)):
        raise ValueError('Invalid reference bank')
    mean=reference.mean(axis=1);net=mean-costs; oracle=np.max(net[list(targets)])
    # Bonferroni over 8 territories and six method-to-no-op gains; reference
    # is independent of every decision. Comparisons among methods are reported
    # as estimates only: these individual intervals are not joint regret CIs.
    methods=tuple(choices)
    result={}
    for name,i in choices.items():
        gain=float(net[i]-mean[baseline])
        r=0. if i==baseline else paired_radius(reference[i],reference[baseline],ALPHA/(8*2*len(methods)))
        result[name]={'selected_index':i,'untested_in_CORA_plan':i not in experiments,'abstained':i==baseline,
            'gain_reference_mean':gain,'gain_reference_interval_simultaneous':[gain-r,gain+r],
            'harm_status':'harmful' if gain+r<0 else ('not_harmful' if gain-r>=0 else 'uncertain'),
            'regret_reference_point':float(oracle-net[i])}
    pairwise={}
    i=choices['conditioned']
    for name in ('rage_budgeted','alieva_single_phase','od_linbai','sequential_halving'):
        j=choices[name]
        # regret(CORA) - regret(comparator) cancels the noisy common oracle.
        difference=float(net[j]-net[i])
        radius=0. if i==j else paired_radius(reference[j],reference[i],ALPHA/(8*2*4))
        pairwise[name]={'cora_minus_comparator_regret':difference,
                        'interval_simultaneous_reference_only':[difference-radius,difference+radius]}
    return {'methods':result,'pairwise':pairwise}


def replay(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    state=json.loads((PILOT/'state.json').read_text())
    if state['stage']!='complete':raise ValueError('Pilot is incomplete')
    input_files=('src/cora/reconfiguration/physical.py','src/cora/reconfiguration/prospective_brasier.py',
                 'third_party/brasier/src/brasier/cora_bridge.py','third_party/brasier/src/brasier/organization.py')
    for p in input_files:
        if digest(ROOT/p)!=state['source_hashes'][p]:raise ValueError('Pilot snapshot mismatch: '+p)
    records=[]
    for context,seeds in SEEDS.items():
        for seed in seeds:
            unit=PILOT/'retrieved/units'/str(seed)
            manifest=json.loads((unit/'manifest.json').read_text())
            report=json.loads((unit/'prefix-4096.json').read_text())
            path=unit/'prefix-4096.npz'
            if digest(path)!=report['array_sha256'] or manifest['context']!=context or manifest['scene_seed']!=seed:
                raise ValueError('Wrong archive/manifest')
            keys=manifest['episode_keys']
            if (len(set(keys['observations'])) != len(keys['observations']) or
                len(set(keys['reference'])) != len(keys['reference']) or
                set(keys['observations']) & set(keys['reference'])):
                raise ValueError('Duplicate or colliding episode keys')
            profile={'domain':'brasier','context':context,'controller':'scripted_fixed'}
            cfg={'gamma':1.,'horizon':{'brasier':120},'edit_cost':.25,'chunk_steps':120}
            adapter=NativeAdapter(profile,cfg,seed)
            with np.load(path,allow_pickle=False) as data:
                exp=data['observations_indices'].astype(int).tolist()
                if exp!=manifest['experiment_ids'] or int(adapter.baseline)!=manifest['baseline'] or data['reference_indices'].tolist()!=list(range(36)):
                    raise ValueError('Pilot catalogue differs from reconstructed one')
                observations=data['observations_normalized_return'].copy()
                if observations.shape!=(11,4096) or np.any((observations<0)|(observations>1)):raise ValueError('Invalid observation bank')
                views={}
                for view,targets in (('all_36',adapter.targets),('common_11',tuple(exp))):
                    public=public_problem(adapter,exp,targets)
                    choices,meta=decide(adapter.features,adapter.costs,adapter.baseline,targets,exp,observations,public)
                    views[view]={'choices':choices,'decisions':meta,'targets':targets}
                reference=data['reference_normalized_return'].copy()
            for view in views.values():
                view['scores']=assess(view.pop('choices'),reference,adapter.costs,adapter.baseline,view.pop('targets'),exp)
            records.append({'context':context,'scene_seed':seed,'pilot_bank_sha256':digest(path),
                            'experiments':exp,'views':views})
            print(context,seed,{view:{k:v['selected_index'] for k,v in data['scores']['methods'].items()} for view,data in views.items()},flush=True)
    result={'stage':'POST-HOC EXPLORATORY; NOT CONFIRMATORY','pilot_snapshot':state['snapshot_sha256'],
        'protocol':{'budget_per_method':BUDGET,'measurement_organizations':11,'recommendation_organizations':36,
        'published_nontransductive_baselines_decision_organizations':11,'common_11_view':'all methods may recommend only the 11 measurement organizations; oracle is also restricted','reference_episodes_per_organization':4096,
        'reference_separate_and_only_used_after_decision':True,'observation_banks_include_more_episodes_than_query_cap':True,
        'rage_feedback_episode_key':'global unique stream step; independent episodes assumed',
        'cora_feedback_episode_key':'same first 256 keys across each of 11 organizations; CRN',
        'cora_model_residual_bound_assumed':ETA,'rage_noise_proxy':.5,
        'alpha_reference':'Each of two separate families: Bonferroni across 8 territories x 2 target views x all method-to-status-quo gains, or x 4 pairwise regret differences; reference only',
        'warning':'pilot data and choice of evaluation studied previously; four territories per context, no confirmation or valid post-selection optimality guarantee'},
        'source_sha256':{str(Path(__file__).relative_to(ROOT)):digest(__file__),
                         **{p:digest(ROOT/p) for p in input_files},
                         **{p:digest(ROOT/p) for p in ('src/cora/benchmarks/rage.py',
                             'src/cora/benchmarks/published_baselines.py','src/cora/benchmarks/alieva.py','src/cora/vendor/rage_upstream.py',
                             'scripts/run_decision_probe_campaign.py')}},'records':records}
    (output/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args();replay(args.output)

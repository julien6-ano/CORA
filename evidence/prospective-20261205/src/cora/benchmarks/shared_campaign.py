"""Independent shared-physics, population and stochastic-continuation assessment."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import jax
import numpy as np
from cora.benchmarks.native_shared import NativeSharedEnv,NativeSharedTrial
from cora.benchmarks.methods import run_method
from cora.benchmarks.problems import encode
from cora.benchmarks.simulation import save_trace
from cora.benchmarks.coverage import json_scalar
from cora.benchmarks.partition_campaign import ROOT,SOURCES

FILES=SOURCES+['benchmarks/native_shared.py','benchmarks/shared_campaign.py','benchmarks/rage.py','vendor/rage_upstream.py','vendor/rage_provenance.json','vendor/RAGE_LICENSE']


def execute(config,output,pilot=False):
    config=Path(config);cfg=json.loads(config.read_text());output=Path(output)
    seeds=cfg['pilot_seeds'] if pilot else cfg['seeds'];cases=cfg['cases']
    plan={'seeds':seeds,'case_ids':[c['id'] for c in cases],'pilot':pilot,'expected_rows':sum(len(seeds)*sum(len(b) for b in c.get('method_budgets',cfg['method_budgets']).values()) for c in cases)}
    digest=hashlib.sha256(config.read_bytes()+b''.join((ROOT/'src/cora'/p).read_bytes() for p in FILES)+json.dumps(plan,sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True,exist_ok=True);manifest=output/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())['fingerprint']!=digest:raise ValueError('Shared campaign source/config changed; use a new output directory')
    if not manifest.exists() and any(output.iterdir()):raise ValueError('Unknown output directory')
    manifest.write_text(json.dumps({**plan,'config':cfg,'fingerprint':digest,'training_steps':0,
          'query_protocol':'method-private deterministic simulation memoization; fresh telemetry every query; stochastic native episodes always fresh; evaluator returns never reused'},indent=2)+'\n')
    provenance=output/'provenance'
    if not provenance.exists():
        provenance.mkdir();shutil.copy2(config,provenance/config.name)
        for p in FILES:
            dest=provenance/'src/cora'/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/'src/cora'/p,dest)
    rows=[];execution=[]
    for case in cases:
        settings={**cfg,'horizon':case.get('horizon',cfg['horizon'])};env=NativeSharedEnv(case,settings['horizon'])
        for seed in seeds:
            folder=output/case['id']/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True);trial=NativeSharedTrial(env,settings,seed)
            ref_path=folder/'reference.json'
            if ref_path.exists():ref=json.loads(ref_path.read_text());values=np.asarray(ref['values']);samples=np.asarray(ref['samples']);metrics=ref['physical_metrics']
            else:
                values,se,samples,metrics=trial.references();x=encode(trial.public.bits,trial.public.family)
                ref={'values':values.tolist(),'standard_errors':se.tolist(),'samples':samples.tolist(),'physical_metrics':metrics,
                     'costs':trial.public.costs.tolist(),'bits':trial.public.bits.tolist(),'family':trial.public.family,
                     'model_rank':int(np.linalg.matrix_rank(x)),'model_projection_residual':float(np.max(np.abs(x@np.linalg.lstsq(x,values,rcond=None)[0]-values))),
                     'initial_positions':trial.base.env_state.pos.tolist(),'mission_goals':trial.base.mission_goals.tolist(),
                     'assignments':[s.organization.assignments.tolist() for s in trial.options],'controller_speed_caps':trial.policy.speed_caps,
                     'roles':trial.base.organization.roles.tolist(),'permissions':env.spec.permissions,'catalogue':trial.catalogue_metadata,
                     'protocol':env.protocol_metadata(),'exploration':trial.policy.exploration,'noise_proxy':trial.public.noise_scale,
                     'native_episode_range':trial.native_range,'reference_rollouts':len(samples)*samples.shape[1]}
                ref_path.write_text(json.dumps(ref,indent=2,default=json_scalar)+'\n')
            net=values-trial.public.costs;method_budgets=case.get('method_budgets',cfg['method_budgets'])
            fitcfg={'ridge':.01,'diagnostic_scale':1.,'validation_noise_established':True,'validation_noise_proxy':trial.public.noise_scale,
                    'validation_observe':trial.observe_deployment,'validation_delta':.05,'validation_fraction':.5,
                    'validation_exact_features':False,'rage_delta':.05,'rage_rounding_factor':10.}
            for method,budgets in method_budgets.items():
                path=folder/f'{method}.json'
                if path.exists():data=json.loads(path.read_text())
                else:
                    trial.start_method();count=trial.executed_rollouts;query=trial.logical_queries;first=len(trial.observation_records)
                    decisions,logs=run_method(method,trial.public,trial.observe,budgets,seed,fitcfg)
                    data={'decisions':decisions,'experiments':logs,'measurements':trial.observation_records[first:],
                          'executed_native_episodes':trial.executed_rollouts-count,'logical_queries':trial.logical_queries-query}
                    if data['executed_native_episodes']!=sum(not r['cached_deterministic_return'] for r in data['measurements']) or data['logical_queries']!=len(logs):raise RuntimeError('Native execution count mismatch')
                    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,default=json_scalar)+'\n');tmp.replace(path)
                execution.append({'case':case['id'],'seed':seed,'method':method,'episodes':data['executed_native_episodes'],
                                  'queries':data['logical_queries'],'logs_match':len(data['experiments'])==data['logical_queries']==len(data['measurements']) and data['executed_native_episodes']==sum(not r['cached_deterministic_return'] for r in data['measurements'])})
                for decision in data['decisions']:
                    index=decision['selected_index'];difference=samples[index]-samples[0]-trial.public.costs[index]+trial.public.costs[0]
                    error=float(difference.std(ddof=1)/np.sqrt(len(difference))) if len(difference)>1 else 0.
                    gain=float(net[index]-net[0]);validation=decision.get('validation')
                    if method.endswith('_validated') and index!=0 and (validation is None or validation['lower_bound']<=0):raise RuntimeError('Accepted without positive fresh-confirmation lower bound')
                    rows.append({'case':case['id'],'seed':seed,'method':method,'budget':decision['budget'],'queries':decision['queries'],
                        'selected_index':index,'noop':index==0,'net_gain_reference':gain,'gain_reference_se':error,
                        'reference_regret':float(net.max()-net[index]),'negative_reference_mean':gain<-1e-6,
                        'negative_reference_approx95ci':gain+1.96*error<-1e-6,'reference_exact':samples.shape[1]==1,
                        'goals_delta':metrics[index]['goals_reached']-metrics[0]['goals_reached'],
                        'collisions_delta':metrics[index]['collisions']-metrics[0]['collisions'],
                        'goals_reached':metrics[index]['goals_reached'],'collisions':metrics[index]['collisions'],
                        'constraint_satisfied':bool(trial.public.valid[index]),'certified_conditional':decision['certified'],
                        'model_audit':decision.get('model_audit'),'rage_truncated':decision.get('truncated'),
                        'rage_identification_stopped':decision.get('identification_stopped'),'wall_seconds':decision['wall_seconds']})
                if seed==seeds[0] and method in ('cora_audited_validated','rage_budgeted_validated','no_op'):
                    index=data['decisions'][-1]['selected_index'];save_trace(folder/f'{method}_trace.npz',trial.trace(index),trial.options[index].organization.assignments)
            print(f'Completed shared {case["id"]}/seed_{seed}',flush=True)
        jax.clear_caches()
    (output/'results.json').write_text(json.dumps(rows,indent=2,default=json_scalar)+'\n')
    (output/'execution_audit.json').write_text(json.dumps({'logs_match':all(r['logs_match'] for r in execution),
            'total_fresh_experimental_episodes':sum(r['episodes'] for r in execution),'details':execution},indent=2)+'\n')
    (output/'audit.json').write_text(json.dumps({'complete':len(rows)==plan['expected_rows'],'rows':len(rows),'expected_rows':plan['expected_rows'],
            'all_constraints_satisfied':all(r['constraint_satisfied'] for r in rows),'budgets_satisfied':all(r['queries']<=r['budget'] for r in rows),'training_steps':0},indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',default='configs/native_shared.json');p.add_argument('--output',default='outputs/native-shared');p.add_argument('--pilot',action='store_true');a=p.parse_args();execute(a.config,a.output,a.pilot)

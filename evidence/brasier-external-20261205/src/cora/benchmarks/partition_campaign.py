"""Predeclared native causal-locality and graph-misspecification experiments."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import jax
import numpy as np
from cora.benchmarks.native_partition import NativePartitionEnv,NativePartitionTrial
from cora.benchmarks.methods import run_method
from cora.benchmarks.problems import encode
from cora.benchmarks.simulation import save_trace
from cora.benchmarks.coverage import json_scalar

ROOT=Path(__file__).resolve().parents[3]
SOURCES=['benchmarks/partition_campaign.py','benchmarks/native_partition.py','benchmarks/native_fixed_campaign.py',
         'benchmarks/native_fixed_policy.py','benchmarks/native_env.py','benchmarks/methods.py',
         'benchmarks/validated_selection.py','benchmarks/published_baselines.py','benchmarks/model_audit.py',
         'benchmarks/contrast_confirmation.py','benchmarks/coverage.py','benchmarks/problems.py',
         'benchmarks/simulation.py','organization.py','features.py']


def execute(config_path,output,pilot=False):
    config_path=Path(config_path);cfg=json.loads(config_path.read_text());output=Path(output)
    seeds=cfg['pilot_seeds'] if pilot else cfg['seeds']
    plan={'contexts':cfg['contexts'],'seeds':seeds,'method_budgets':cfg['method_budgets'],'pilot':pilot,
          'expected_rows':len(seeds)*len(cfg['contexts'])*sum(len(v) for v in cfg['method_budgets'].values())}
    content=b''.join((ROOT/'src/cora'/p).read_bytes() for p in SOURCES)
    digest=hashlib.sha256(config_path.read_bytes()+content+json.dumps(plan,sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True,exist_ok=True);manifest=output/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())['fingerprint']!=digest:
        raise ValueError('Partition source/config changed: choose a new output directory')
    if not manifest.exists() and any(output.iterdir()):raise ValueError('Unrecognized output directory')
    manifest.write_text(json.dumps({**plan,'fingerprint':digest,'config':cfg,'training_steps':0,
        'reference':'exact deterministic native simulator value; observations add declared centered Gaussian telemetry noise',
        'method_applicability':'Different declared budgets respect each published algorithm minimum; compare methods only at common budgets'},indent=2)+'\n')
    provenance=output/'provenance'
    if not provenance.exists():
        provenance.mkdir();shutil.copy2(config_path,provenance/config_path.name)
        for path in SOURCES:
            dest=provenance/'src/cora'/path;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/'src/cora'/path,dest)
    rows=[]
    for context in cfg['contexts']:
        env=NativePartitionEnv(context,cfg['horizon'])
        for seed in seeds:
            folder=output/context/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
            trial=NativePartitionTrial(env,cfg,seed);reference=folder/'reference.json'
            if reference.exists():
                stored=json.loads(reference.read_text());values=np.asarray(stored['values']);metrics=stored['physical_metrics']
            else:
                values=trial.reference();metrics=trial.reference_metrics();x=encode(trial.public.bits,trial.public.family)
                residual=float(np.max(np.abs(x@np.linalg.lstsq(x,values,rcond=None)[0]-values)))
                reference.write_text(json.dumps({'values':values.tolist(),'costs':trial.public.costs.tolist(),
                    'bits':trial.public.bits.tolist(),'catalogue':trial.catalogue_metadata,'model_rank':int(np.linalg.matrix_rank(x)),'family':trial.public.family,'model_projection_residual':residual,'physical_metrics':metrics,
                    'controller_speed_caps':trial.policy.speed_caps,'telemetry_noise_std':trial.public.noise_scale,
                    'initial_positions':trial.base.env_state.pos.tolist(),'mission_goals':trial.base.mission_goals.tolist(),
                    'assignments':[s.organization.assignments.tolist() for s in trial.options],
                    'roles':trial.base.organization.roles.tolist(),'role_names':env.spec.role_names,
                    'permissions':env.spec.permissions,'protocol':env.protocol_metadata()},indent=2)+'\n')
                if context=='isolated' and residual>1e-4:
                    raise RuntimeError('Physical-isolation invariant failed; preserve this seed and investigate, do not filter it out')
            net=values-trial.public.costs
            settings={'ridge':.01,'diagnostic_scale':cfg['diagnostic_scale'],'validation_noise_established':True,
                      'validation_noise_proxy':trial.public.noise_scale,'validation_observe':trial.observe_deployment,
                      'validation_exact_features':context=='coupled','validation_delta':.05,'validation_fraction':.5}
            for method,budgets in cfg['method_budgets'].items():
                path=folder/f'{method}.json'
                if path.exists():saved=json.loads(path.read_text());decisions=saved['decisions']
                else:
                    trial.start_method();before=trial.executed_rollouts;first=len(trial.observation_records)
                    query_start=trial.logical_queries
                    decisions,logs=run_method(method,trial.public,trial.observe,budgets,seed,settings)
                    saved={'decisions':decisions,'experiments':logs,
                           'measurement_records':trial.observation_records[first:],
                           'executed_native_simulations':trial.executed_rollouts-before,
                           'logical_measurement_queries':trial.logical_queries-query_start,
                           'cache_protocol':'deterministic native returns cached within method only; references never reused; each query gets independent telemetry noise'}
                    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(saved,indent=2,default=json_scalar)+'\n');tmp.replace(path)
                for decision in decisions:
                    index=decision['selected_index'];gain=float(net[index]-net[0])
                    seen={log['index'] for log in saved['experiments'] if (log['checkpoint']==decision['budget'] if 'checkpoint' in log else log['step']<=decision['budget'])}
                    heldout=[i for i in range(len(values)) if i not in seen and trial.public.bits[i].sum()>1]
                    prediction=decision['predictions']
                    rows.append({'context':context,'seed':seed,'method':method,'budget':decision['budget'],
                                 'selected_index':index,'queries':decision['queries'],'regret':float(net.max()-net[index]),
                                 'net_gain':gain,'harmful':gain<-1e-6,'noop':index==0,'certified_conditional':decision['certified'],
                                 'heldout_compounds':len(heldout),'heldout_rmse':float(np.sqrt(np.mean((np.asarray(prediction)[heldout]-values[heldout])**2))) if prediction is not None and heldout else None,
                                 'model_audit':decision.get('model_audit'),'constraint_satisfied':bool(trial.public.valid[index]),
                                 'experiment_cost':decision['experiment_cost'],'wall_seconds':decision['wall_seconds']})
                    rows[-1].update(goals_reached=metrics[index]['goals_reached'],
                                    goals_delta=metrics[index]['goals_reached']-metrics[0]['goals_reached'],
                                    collisions=metrics[index]['collisions'],
                                    collisions_delta=metrics[index]['collisions']-metrics[0]['collisions'],
                                    goal_time_censored=metrics[index]['mean_goal_time_censored'])
                if seed==seeds[0] and method in ('cora_audited_validated','no_op'):
                    selected=decisions[-1]['selected_index'];trace=trial.trace(selected)
                    save_trace(folder/f'{method}_trace.npz',trace,trial.options[selected].organization.assignments)
            print(f'Completed partition {context}/seed_{seed}',flush=True)
        jax.clear_caches()
    (output/'results.json').write_text(json.dumps(rows,indent=2,default=json_scalar)+'\n')
    (output/'audit.json').write_text(json.dumps({'complete':len(rows)==plan['expected_rows'],'rows':len(rows),
            'expected_rows':plan['expected_rows'],'all_constraints_satisfied':all(r['constraint_satisfied'] for r in rows),
            'budgets_satisfied':all(r['queries']<=r['budget'] for r in rows),'training_steps':0},indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',default='configs/native_partition.json');p.add_argument('--output',default='outputs/native-partition');p.add_argument('--pilot',action='store_true')
    a=p.parse_args();execute(a.config,a.output,a.pilot)

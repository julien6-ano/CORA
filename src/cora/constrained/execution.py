"""Balanced, checkpointed v2 units. References never enter public selectors."""
from pathlib import Path
from dataclasses import replace
import time
import numpy as np
from cora.server.storage import atomic_json,read_json,seal,verify_unit,attempt,append_json
from cora.server.execution import finish_task,recover_task
from cora.server.episodes import save_arrays
from .protocols import profile_id,result_path,AnalyticTrial,catalogue
from .trials import PhysicalTrial,aliases
from .records import Recorder
from .enrichment import calibrate,decide,SharedCalibration
from .features import BlockFeatures
from .identifiability import implicit_basis,diagnose


def references(root,trial,p,seed):
    folder=root/'references'/profile_id(p)/f'seed_{seed}'
    if (folder/'COMPLETED.json').exists():
        verify_unit(folder);data=read_json(folder/'values.json');trial.values=np.array(data['values']);return data
    directory=attempt(folder)
    if not getattr(trial,'native',False):
        data={'values':trial.values.tolist(),'costs':trial.public.costs.tolist(),'states':[list(s) for s in trial.states],'episodes':[],'diagnostics':trial.diagnostics}
    else:
        # Complete prior source episodes can be reused even if the surrounding
        # catalogue checkpoint was interrupted. Partial episodes stay forensic.
        previous={}
        for episode in folder.glob('attempt-*/episodes/query_*/COMPLETED.json'):
            verify_unit(episode.parent);meta=read_json(episode)['summary']['metadata']
            if meta['seed']==seed:previous.setdefault(meta['organization_index'],episode.parent)
        recorder=Recorder(directory,trial,seed,0,902,{'purpose':'evaluation_reference','seed':seed,'profile':profile_id(p)})
        values=[];paths=[];metrics=[]
        for i in range(len(trial.states)):
            if i in previous:
                source=previous[i];summary=read_json(source/'COMPLETED.json')['summary'];value=summary['return']
            else:
                recorder(i,recorder.calls,'reference')
                source=directory/f'episodes/query_{recorder.calls-1:06d}'
                summary=read_json(source/'COMPLETED.json')['summary'];value=summary['return']
            values.append(value);paths.append(str(source.relative_to(folder)));metrics.append(summary)
        trial.values=np.array(values)
        data={'values':values,'episodes':paths,'metrics':metrics,'costs':trial.public.costs.tolist(),
              'states':[list(s) for s in trial.states],'diagnostics':trial.diagnostics,
              'assignments':[s.organization.assignments.tolist() for s in trial.options],
              'organization_metadata':{'agent_groups':[i//3 for i in range(trial.env.num_agents)],
                'agent_roles':trial.env.initial.roles.tolist(),'role_groups':[g for g in range(trial.env.blocks) for _ in range(2)],
                'permissions':trial.env.spec.permissions,'role_names':trial.env.spec.role_names}}
    atomic_json(directory/'values.json',data);seal(directory,{'evaluation_only':True})
    atomic_json(folder/'values.json',{**data,'attempt':directory.name});seal(folder,{'evaluation_only':True})
    return read_json(folder/'values.json')


def shared_calibration(root,trial,p,seed,budget):
    folder=root/'shared_calibration'/profile_id(p)/f'seed_{seed}'/f'B_{budget}'
    if (folder/'COMPLETED.json').exists():
        verify_unit(folder);d=read_json(folder/'calibration.json')
        return SharedCalibration(BlockFeatures(tuple(d['domains']),tuple(map(tuple,d['pairs']))),d['structure'],d['audit'],d['charged_queries'],str(folder.relative_to(root)))
    directory=attempt(folder);rec=Recorder(directory,trial,seed,budget,412,{'purpose':'shared_structure_audit','profile':profile_id(p)})
    data=calibrate(trial.base,trial.states,trial.experiments,rec,budget,seed,trial.public.noise_scale,str(folder.relative_to(root)))
    encoded={'domains':list(data.features.domains),'pairs':[list(pair) for pair in data.features.pairs],
             'structure':data.structure,'audit':data.audit,'charged_queries':data.charged_queries}
    atomic_json(directory/'calibration.json',encoded);seal(directory,{'charged_queries':data.charged_queries})
    atomic_json(folder/'calibration.json',{**encoded,'attempt':directory.name});seal(folder,{'charged_queries':data.charged_queries})
    return data


def execute_item(root,config,p,seed,env=None):
    from cora.benchmarks.methods import run_method
    root=Path(root);native=p['protocol']=='physical'
    if p['protocol']=='implicit':
        for method in p['methods']:
            task=(root/result_path(p,seed,method,0)).parent
            if (task/'COMPLETED.json').exists():verify_unit(task);continue
            if recover_task(task):continue
            directory=attempt(task);start=time.monotonic();c=catalogue(p['blocks'],'chain');f=BlockFeatures((6,)*p['blocks'])
            result=implicit_basis(c,c,f,(0,)*p['blocks'])
            if p['blocks']==4:
                states=c.enumerate();reference_rank=int(np.linalg.matrix_rank(f.matrix(states)))
                if result['rank']!=reference_rank:raise RuntimeError('Explicit/implicit rank mismatch')
                result['explicit_rank_verified']=reference_rank
            row={'protocol':'implicit','case':p['case'],'controller':p['controller'],'seed':seed,'method':method,'budget':0,
                 'queries':0,'status':'completed','elapsed_seconds':time.monotonic()-start,'implicit_certificate':result,
                 'catalogue_count':c.count(),'cartesian_count':6**p['blocks']}
            finish_task(task,directory,row)
        return
    trial=PhysicalTrial(p,config,seed,env) if native else AnalyticTrial(p,config,seed)
    reference=references(root,trial,p,seed);reference_path=str((root/'references'/profile_id(p)/f'seed_{seed}').relative_to(root))
    for budget in p['budgets']:
        calibration=None
        for method in p['methods']:
            task=(root/result_path(p,seed,method,budget)).parent
            if (task/'COMPLETED.json').exists():verify_unit(task);continue
            if recover_task(task):continue
            directory=attempt(task);start=time.monotonic();used=aliases(trial) if method.endswith('_quotient_off') else trial
            rec=Recorder(directory,used,seed,budget,513,{'run_id':root.name,'profile':profile_id(p),'method':method})
            result=None
            if p['protocol']=='identifiability':
                d,logs=run_method({'active':'cora_no_confidence','uniform':'factorized_uniform','rage':'rage_budgeted'}[method],used.public,
                                 lambda i,t:rec(i,t,'discovery'),[budget],seed,{'ridge':.01,'diagnostic_scale':1.,'validation_noise_proxy':used.public.noise_scale,'trace_callback':rec.diagnostic})
                result={'status':'completed','queries':rec.calls,'selected_index':d[-1]['selected_index'],
                        'predictions_before_confirmation':d[-1]['predictions'],'proposal':d[-1]}
            elif method=='no_op':result={'status':'completed','queries':0,'selected_index':used.public.noop}
            else:
                discovery,variant=method.split('_',1)
                if variant=='local' and calibration is None:calibration=shared_calibration(root,trial,p,seed,budget)
                result=decide(used.public,used.states,used.base,rec,budget,seed,discovery,variant,calibration if variant=='local' else None)
            row={'protocol':p['protocol'],'case':p['case'],'controller':p['controller'],'seed':seed,'method':method,'budget':budget,
                 'queries':result['queries'],'status':result['status'],'decision':result,'elapsed_seconds':time.monotonic()-start,
                 'reference_path':reference_path,'catalogue_size':len(used.states),'unique_organizations':len(trial.states),
                 'diagnostics_reference':reference_path+'/values.json','constraint_satisfied':True,'method_measurements':rec.calls,
                 'metadata':used.public.feature_metadata}
            if result['status']=='completed':
                selected=result['selected_index'];net=used.values-used.public.costs;row.update(regret=float(net.max()-net[selected]),
                    gain=float(net[selected]-net[used.public.noop]),adopted=selected!=used.public.noop,
                    harmful_reference_mean=bool(net[selected]<net[used.public.noop]-1e-10),selected_index=int(selected))
                if 'predictions_before_confirmation' in result:
                    pred=np.asarray(result['predictions_before_confirmation']);held=used.heldout
                    identifiable=np.array(used.diagnostics['value_identifiable'])
                    row.update(target_count=len(used.targets),identifiable_target_count=int(identifiable[used.targets].sum()),
                        heldout_count=len(held),heldout_rmse=float(np.sqrt(np.mean((pred[held]-used.values[held])**2))) if len(held) else None,
                        identifiable_heldout_rmse=float(np.sqrt(np.mean((pred[held[identifiable[held]]]-used.values[held[identifiable[held]]])**2))) if np.any(identifiable[held]) else None)
                    save_arrays(directory/'prediction_before_confirmation.npz',{'predictions':pred,'identifiable':identifiable,'heldout':held})
                if native:
                    original=int(used.alias_source[selected]) if hasattr(used,'alias_source') else selected
                    summary=reference['metrics'][original];baseline=reference['metrics'][0]
                    row.update(selected_reference_episode=reference['episodes'][original],selected_assignments=reference['assignments'][original],
                        goals_reached=summary['goals_reached'],collisions=summary['collisions'],
                        goals_delta=summary['goals_reached']-baseline['goals_reached'],collisions_delta=summary['collisions']-baseline['collisions'])
            finish_task(task,directory,row)

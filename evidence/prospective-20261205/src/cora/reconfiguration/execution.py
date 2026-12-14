"""Progressive native episodes, shared observations and independent references."""
from pathlib import Path
import hashlib
import json
import numpy as np
from cora.server.storage import atomic_json,read_json,seal,verify_unit,attempt,append_json
from cora.server.execution import finish_task,recover_task
from .protocols import profile_id,result_path
from .selection import decide


def stream_seed(seed,*parts):
    return int.from_bytes(hashlib.sha256(json.dumps([seed,*parts],separators=(',',':')).encode()).digest()[:16],'big')


class AnalyticAdapter:
    domain='analytic'
    def __init__(self,profile,config,seed):
        from itertools import product
        from cora.constrained.features import BlockFeatures
        from .paths import block_moves,shortest_plans
        self.profile,self.config,self.seed=profile,config,seed
        self.states=tuple(s for s in product(range(3),repeat=2) if s not in ((0,1),(1,0)))
        self.features=BlockFeatures((3,3)).matrix(self.states);self.baseline=0
        self.targets=tuple(range(len(self.states)))
        self.experiments=tuple(i for i,s in enumerate(self.states) if profile['context']!='restricted' or s[0]!=2)
        theta=np.random.default_rng(seed).uniform(-.03,.03,self.features.shape[1]);theta[0]=.5
        residual=np.array([.02*(s==(2,1)) for s in self.states]) if profile['context']=='pair_interaction' else np.zeros(len(self.states))
        self._values=self.features@theta+residual
        self.routes=shortest_plans(len(self.states),block_moves(self.states,1,unit_cost=config['edit_cost']),0)
        self.costs=self.routes['costs']
    def public_metadata(self):
        return {'domain':'analytic','controller':'fixed','features':self.features.tolist(),'states':[list(s) for s in self.states],
                'baseline':0,'targets':list(self.targets),'experiment_indices':list(self.experiments),
                'deployment_costs':self.costs.tolist(),'return_range':[0.,1.],'structural_bound_established':True,
                'bound_provenance':{'construction':'declared bounded additive-plus-single-residual numerical test; uniform noise .05'},'noise_proxy_normalized':.05,'noise_proxy_established':True,'noise_proxy_provenance':'known independent additive Uniform[-.05,.05] generator, not an estimated variance'}


class ObservationService:
    def __init__(self,root,adapter,profile,seed,budget,method):
        self.root=Path(root);self.adapter=adapter;self.profile=profile;self.seed=seed;self.budget=budget;self.method=method
        self.counts={'proposal':0,'confirmation':0,'reference':0};self.log=[];self.log_path=None;self.public=adapter.public_metadata()
    def sample(self,index,phase):
        if phase not in self.counts:raise ValueError('Unknown data phase')
        adapter=self.adapter;public=self.public
        if phase!='reference' and index not in public['experiment_indices']:raise ValueError('Forbidden experiment')
        group='uniform_common' if self.method.startswith('uniform_') and phase=='proposal' else self.method
        step=self.counts[phase];self.counts[phase]+=1
        key=stream_seed(self.seed,self.profile['domain'],self.profile['context'],self.budget,group,phase,step,index)
        relative=Path('observations')/profile_id(self.profile)/f'seed_{self.seed}'/f'B_{self.budget}'/group/phase/f'query_{step:06d}_org_{index}'
        task=self.root/relative;cached=(task/'COMPLETED.json').exists()
        if cached:
            verify_unit(task);summary=read_json(task/'value.json');value=summary['value']
            if (summary['seed'],summary['organization_index'],summary['phase'])!=(key,index,phase):raise ValueError('Cached source identity mismatch')
        else:
            task.mkdir(parents=True,exist_ok=True)
            completed=[p.parent for p in task.glob('attempt-*/episode/COMPLETED.json')]
            directory=attempt(task)
            if adapter.domain=='analytic':
                raw=float(adapter._values[index]);noise=float(np.random.default_rng(key).uniform(-.05,.05))
                value=raw+noise;summary={'value':value,'raw_return':raw,'added_noise':noise,'physical_episode':None}
            else:
                import jax
                if completed:
                    episode=completed[0];stats=verify_unit(episode);value=(stats['return']-adapter.low)/(adapter.high-adapter.low)
                else:
                    episode=directory/'episode';value,stats=adapter.record(episode,int(index),np.random.SeedSequence(key).generate_state(2),phase)
                summary={'value':value,'raw_return':stats['return'],'added_noise':0.,'metrics':stats,
                         'physical_episode':str(episode.relative_to(self.root))}
            atomic_json(task/'value.json',{**summary,'seed':key,'organization_index':int(index),'phase':phase,'evaluation_only':phase=='reference'})
            atomic_json(directory/'status.json',{'state':'completed'})
            seal(task,{'complete_measurement':True,'evaluation_only':phase=='reference'})
        self.log.append({'step':sum(self.counts.values())-1,'phase':phase,'organization_index':int(index),
            'source':str(relative),'value':float(value),'source_key':key,'shared_completed_measurement':cached,
            'evaluation_only':phase=='reference'})
        if self.log_path is not None:append_json(self.log_path,self.log[-1])
        return float(value)


def reference(root,adapter,p,seed,config):
    from .physical import hoeffding_radius
    folder=Path(root)/'references'/profile_id(p)/f'seed_{seed}'
    if (folder/'COMPLETED.json').exists():verify_unit(folder);return read_json(folder/'values.json')
    folder.mkdir(parents=True,exist_ok=True);service=ObservationService(root,adapter,p,seed,0,'evaluation_reference')
    if adapter.domain=='analytic':values=adapter._values.tolist();error=0.;samples=[]
    else:
        samples=[];values=[]
        for i in range(len(adapter.states)):
            outcomes=[service.sample(i,'reference') for _ in range(config['reference_repetitions'])]
            samples.append(outcomes);values.append(float(np.mean(outcomes)))
        error=hoeffding_radius(0.,1.,config['reference_repetitions'],config['delta']/len(values))
    data={'values':values,'uniform_reference_halfwidth':error,'reference_role':'evaluation_only Monte Carlo means; not population truth',
          'measurements':service.log,'repetitions':config['reference_repetitions'] if adapter.domain!='analytic' else 0,
          'exact_analytic_reference':adapter.domain=='analytic'}
    atomic_json(folder/'values.json',data);seal(folder,{'evaluation_only':True});return data


def execute_item(root,config,p,seed,adapter=None):
    from .physical import NativeAdapter
    root=Path(root)
    adapter=adapter or (AnalyticAdapter(p,config,seed) if p['domain']=='analytic' else NativeAdapter(p,config,seed))
    public=adapter.public_metadata();ref=reference(root,adapter,p,seed,config)
    values=np.array(ref['values']);costs=np.array(public['deployment_costs']);net=values-costs;baseline=public['baseline'];targets=public['targets']
    for budget in p['budgets']:
        for method in p['methods']:
            task=(root/result_path(p,seed,method,budget)).parent
            if (task/'COMPLETED.json').exists():verify_unit(task);continue
            if recover_task(task):continue
            directory=attempt(task);service=ObservationService(root,adapter,p,seed,budget,method)
            service.log_path=directory/'measurements.jsonl'
            result=decide(public,service.sample,method,budget,seed,{**config,'diagnostic_callback':lambda event:append_json(directory/'model_events.jsonl',{'after_query':len(service.log),**event})})
            if result['queries']!=len(service.log) or result['queries']>budget:raise RuntimeError('Actual query count/budget mismatch')
            selected=result['selected_index'];reference_error=ref['uniform_reference_halfwidth']
            if selected not in adapter.targets:raise ValueError('Deployment target is unreachable')
            path=adapter.routes['plans'][selected]
            for index in path:
                if adapter.domain=='jaxnav':adapter.native.assert_query(index,'adoption')
                elif adapter.domain=='brasier':adapter.native.spec.validate(adapter.assignments[index])
            mean_regret=float(net[targets].max()-net[selected]);gain=float(net[selected]-net[baseline])
            pred=result['predictions_before_confirmation'];coverage=result['coverage'];held=[i for i in targets if result.get('counts',[1]*len(values))[i]==0]
            pred_error=None
            if pred is not None:
                supported=[i for i in held if pred[i] is not None]
                if supported:pred_error=float(np.sqrt(np.mean([(pred[i]-(values[i]-values[baseline]))**2 for i in supported])))
            row={'protocol':'augmentation','case':p['case'],'controller':p['controller'],'domain':p['domain'],'seed':seed,'method':method,'budget':budget,
                'deployment_plan':{'indices':path,'states':[list(adapter.states[i]) for i in path],'cost':float(costs[selected]),'every_prefix_validated':True},
                'status':'completed','method_supported':result.get('method_supported',True),'queries':result['queries'],'decision':result,'public_metadata':public,
                'regret':mean_regret,'reference_regret_interval':[max(0.,mean_regret-2*reference_error),mean_regret+2*reference_error],
                'gain':gain,'reference_gain_interval':[gain-2*reference_error,gain+2*reference_error],
                'adopted':selected!=baseline,'harmful_reference_mean':gain<0,'harmful_resolved_by_reference':gain+2*reference_error<0,
                'target_count':len(targets),'identifiable_target_count':sum(coverage[i] for i in targets) if coverage else None,
                'heldout_count':len(held),'identifiable_heldout_rmse':pred_error,'constraint_satisfied':True,
                'reference_path':str((root/'references'/profile_id(p)/f'seed_{seed}').relative_to(root)),
                'physical_bounds_used_for_confirmation':True,'structural_bound_established':public['structural_bound_established']}
            finish_task(task,directory,row)

"""Native JaxMARL reconfiguration evaluation with fixed local controllers.

No training, no demonstration replay or hardcoded intervention outcomes.
JaxNav permutes native goals; SMAX redirects mission commitments to permit
joint focus. Reference rollouts are independent and unavailable to learners.
"""
import argparse
import hashlib
import json
import shutil
import time
from itertools import product
from functools import partial
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from cora.benchmarks.native_env import NativeOrganizationEnv
from cora.benchmarks.native_fixed_policy import NativeFixedPolicy
from cora.benchmarks.problems import PublicProblem
from cora.benchmarks.methods import run_method
from cora.benchmarks.simulation import simulate,save_trace
from cora.features import FeatureEncoder
from cora.mission_commitments import MissionCommitmentSpec

ROOT=Path(__file__).resolve().parents[3]
SOURCE_FILES=['benchmarks/native_fixed_campaign.py','benchmarks/native_fixed_policy.py',
              'benchmarks/native_env.py','benchmarks/methods.py','benchmarks/published_baselines.py',
              'benchmarks/validated_selection.py','benchmarks/contrast_confirmation.py',
              'benchmarks/simulation.py','benchmarks/problems.py','organization.py',
              'mission_commitments.py','features.py','benchmarks/model_audit.py']


@partial(jax.jit,static_argnums=(0,1,6,7))
def native_values(env,policy,states,indices,streams,seed,horizon,gamma):
    selected=jax.tree.map(lambda x:x[indices],states)
    def one(state,stream):
        key=jax.random.fold_in(jax.random.PRNGKey(seed),stream)
        return simulate(env,policy,state,key,horizon,gamma)['return']
    return jax.vmap(one)(selected,streams)


class NativeFixedTrial:
    def __init__(self,env,config,seed,context):
        self.env,self.config,self.seed,self.context=env,config,seed,context
        _,self.base=env.reset(jax.random.PRNGKey(seed))
        caps=[1.]*env.num_agents
        impaired=seed%env.num_agents
        if context=='degraded':
            if env.domain=='jaxnav':caps[impaired]=.5
            if env.domain=='smax':
                inner=self.base.env_state
                state=inner.state.replace(unit_health=inner.state.unit_health.at[impaired].multiply(.35))
                self.base=self.base.replace(env_state=inner.replace(state=state))
        if not hasattr(env,'_fixed_policy_cache'):env._fixed_policy_cache={}
        if tuple(caps) not in env._fixed_policy_cache:
            env._fixed_policy_cache[tuple(caps)]=NativeFixedPolicy(env,tuple(caps),exploration=0.)
        self.policy=env._fixed_policy_cache[tuple(caps)]
        if env.domain=='smax':
            env.spec=MissionCommitmentSpec(tuple(env.agents),tuple(env.spec.missions),
                    permissions=(tuple(True for _ in env.spec.missions),),
                    minimum=(0,)*env.num_agents,maximum=(env.num_agents,)*env.num_agents)
            bits=np.array(list(product((0,1),repeat=env.num_agents-1)),int)
            self.options=[]
            for row in bits:
                assignments=self.base.organization.assignments
                for agent,bit in enumerate(row,1):
                    if bit:assignments=assignments.at[agent].set(0)
                org=self.base.organization.replace(assignments=assignments,
                       version=self.base.organization.version+jnp.array(bool(row.any()),jnp.int32))
                env.spec.validate(org)
                self.options.append(self.base.replace(organization=org))
            # Three marine enemies do not heal; normalized total damage <= 1,
            # plus at most one win bonus before terminal freezing. Hoeffding.
            self.noise_proxy=(1+float(env._env._env.won_battle_bonus))/2
            self.noise_basis='3m non-healing enemies: discounted episode return in [0, 1 + win_bonus]; Hoeffding proxy half this range'
        else:
            interventions=env.candidates(self.base.organization)
            bits=np.asarray([option.bits for option in interventions],int)
            self.options=[env.intervene(self.base,option)[1] for option in interventions]
            self.noise_proxy=0.
            self.noise_basis='Fixed reset and goal assignment, deterministic local controller and JaxNav step_env; rollout key cannot affect return'
        self.public=PublicProblem(f'{env.domain}_{context}_fixed',bits,
                config['swap_cost']*bits.sum(1),np.ones(len(bits),bool),
                FeatureEncoder.from_hyperedges(bits.shape[1],(tuple(range(bits.shape[1])),)).family,
                self.noise_proxy,self.policy.version)
        self._states=jax.tree.map(lambda *xs:jnp.stack(xs),*self.options)
        self.executed_rollouts=0

    def many(self,indices,streams):
        indices=np.asarray(indices,np.int32);streams=np.asarray(streams,np.uint32)
        result=np.asarray(native_values(self.env,self.policy,self._states,indices,streams,self.seed,
                                        self.config['horizon'],self.config['gamma']),float)
        self.executed_rollouts+=len(indices)
        if self.env.domain=='smax' and (np.any(result<-1e-6) or np.any(result>2+1e-5)):
            raise RuntimeError('Configured SMAX reward violated the established episode bound')
        return result

    def observe(self,index,step):
        return float(self.many([index],[1000+step])[0])

    def observe_deployment(self,index,step):
        return float(self.many([index],[200000+step])[0])

    def reference(self,repeats):
        samples=[]
        if self.env.domain=='jaxnav':repeats=1  # Exact deterministic simulator value, not duplicated pseudo-samples.
        for index in range(len(self.options)):
            # Same evaluation stream across decisions yields paired references.
            samples.append(self.many(np.full(repeats,index),np.arange(1000000,1000000+repeats)))
        return np.asarray(samples)

    def trace(self,index):
        return simulate(self.env,self.policy,self.options[index],jax.random.fold_in(jax.random.PRNGKey(self.seed),3000000),self.config['horizon'],self.config['gamma'])


def execute(config_path,output,pilot=False):
    config_path=Path(config_path);config=json.loads(config_path.read_text());output=Path(output)
    seeds=config['pilot_seeds'] if pilot else config['seeds']
    plan={'seeds':seeds,'domains':config['domains'],'contexts':config['contexts'],
          'methods':config['methods'],'budgets':config['budgets'],'pilot':pilot,
          'expected_rows':len(seeds)*len(config['domains'])*len(config['contexts'])*len(config['methods'])*len(config['budgets'])}
    content=b''.join((ROOT/'src/cora'/p).read_bytes() for p in SOURCE_FILES)
    fingerprint=hashlib.sha256(config_path.read_bytes()+content+json.dumps(plan,sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True,exist_ok=True);manifest=output/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())['fingerprint']!=fingerprint:
        raise ValueError('Native source/config changed; preserve this output and choose a new directory')
    if not manifest.exists() and any(output.iterdir()):raise ValueError('Unrecognized output directory')
    manifest.write_text(json.dumps({**plan,'fingerprint':fingerprint,'config':config,'training_steps':0,
        'oracle':'independent Monte Carlo reference; not exact for SMAX',
        'support':'complete native interaction family; no causal locality reduction claimed'},indent=2)+'\n')
    provenance=output/'provenance'
    if not provenance.exists():
        provenance.mkdir();shutil.copy2(config_path,provenance/config_path.name)
        for file in SOURCE_FILES:
            dest=provenance/'src/cora'/file;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(ROOT/'src/cora'/file,dest)
    rows=[]
    for domain in config['domains']:
        for context in config['contexts']:
            env=NativeOrganizationEnv(domain,horizon=config['horizon'],**config['options'][domain])
            for seed in seeds:
                folder=output/domain/context/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
                trial=NativeFixedTrial(env,config,seed,context)
                refpath=folder/'reference.json'
                if refpath.exists():samples=np.asarray(json.loads(refpath.read_text())['samples'])
                else:
                    samples=trial.reference(config['reference_repeats'])
                    refpath.write_text(json.dumps({'samples':samples.tolist(),
                        'noise_proxy':trial.noise_proxy,'noise_basis':trial.noise_basis,
                        'bits':trial.public.bits.tolist(),'costs':trial.public.costs.tolist(),
                        'assignments':[state.organization.assignments.tolist() for state in trial.options],
                        'controller_speed_caps':trial.policy.speed_caps,'impaired_agent':seed%env.num_agents if context=='degraded' else None,
                        'protocol':{**env.protocol_metadata(),
                            'organizational_intervention':'agents 1/2 may commit to joint focus mission 0' if domain=='smax' else 'native navigation goal permutation',
                            'commitment_cardinality':'0..3 executors per mission, one commitment per agent' if domain=='smax' else 'exactly one executor per goal mission',
                            'elementary_edits':'agent i -> shared focus mission 0 (i=1,2)' if domain=='smax' else 'ordered pairwise goal delegation swaps',
                            'ordered_swaps':None if domain=='smax' else env.protocol_metadata()['ordered_swaps']}},indent=2)+'\n')
                means=samples.mean(1);net=means-trial.public.costs
                settings={'ridge':.01,'diagnostic_scale':1.,'validation_noise_established':True,
                          'validation_noise_proxy':trial.noise_proxy,'validation_exact_features':True,
                          'validation_observe':trial.observe_deployment,'validation_delta':.05,'validation_fraction':.5}
                for method in config['methods']:
                    path=folder/f'{method}.json'
                    if path.exists():saved=json.loads(path.read_text());decisions=saved['decisions']
                    else:
                        start=time.perf_counter();before=trial.executed_rollouts
                        decisions,logs=run_method(method,trial.public,trial.observe,config['budgets'],seed,settings)
                        saved={'decisions':decisions,'experiments':logs,'elapsed_seconds':time.perf_counter()-start,
                               'executed_experiment_rollouts':trial.executed_rollouts-before}
                        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(saved,indent=2)+'\n');tmp.replace(path)
                    for decision in decisions:
                        index=decision['selected_index'];difference=samples[index]-samples[0]-trial.public.costs[index]
                        se=float(difference.std(ddof=1)/np.sqrt(len(difference))) if len(difference)>1 else 0.
                        rows.append({'domain':domain,'context':context,'seed':seed,'method':method,'budget':decision['budget'],
                                     'selected_index':index,'queries':decision['queries'],'mc_reference_regret':float(net.max()-net[index]),
                                     'net_gain_mc':float(difference.mean()),'gain_reference_se':se,
                                     'harmful_reference_mean':bool(difference.mean()<-1e-6),
                                     'harmful_reference_approx_95ci':bool(difference.mean()+1.96*se<-1e-6),
                                     'noop':index==0,'certified_conditional':decision['certified'],
                                     'constraint_satisfied':bool(trial.public.valid[index]),'wall_seconds':decision['wall_seconds']})
                    if seed==seeds[0]:
                        index=decisions[-1]['selected_index'];trace=trial.trace(index)
                        save_trace(folder/f'{method}_trace.npz',trace,trial.options[index].organization.assignments)
                print(f'Completed native {domain}/{context}/seed_{seed}',flush=True)
            jax.clear_caches()
    (output/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
    audit={'complete':len(rows)==plan['expected_rows'],'rows':len(rows),'expected_rows':plan['expected_rows'],
           'all_constraints_satisfied':all(row['constraint_satisfied'] for row in rows),
           'budgets_satisfied':all(row['queries']<=row['budget'] for row in rows),'training_steps':0}
    (output/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/native_fixed.json');p.add_argument('--output',default='outputs/native-fixed');p.add_argument('--pilot',action='store_true')
    args=p.parse_args();execute(args.config,args.output,args.pilot)


if __name__=='__main__':main()

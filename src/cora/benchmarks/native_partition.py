"""Native JaxNav instances separating symbolic groups from causal isolation.

Two fixed groups, three goal missions each, and interacting intra-group swaps.
Closed rooms isolate dynamics; a shared hall may couple the same groups.
Only initial levels and organizational adapters change, never native physics.
"""
from itertools import combinations
from functools import partial
import jax
import jax.numpy as jnp
import numpy as np
from jaxmarl.environments.jaxnav.jaxnav_env import JaxNav,EnvInstance
from jaxmarl.environments.spaces import Box,Discrete
from cora.organization import OrganizationSpec,Organization
from cora.benchmarks.native_env import NativeOrganizationEnv,NativeState
from cora.benchmarks.native_fixed_policy import NativeFixedPolicy
from cora.benchmarks.native_fixed_campaign import native_values
from cora.benchmarks.problems import PublicProblem
from cora.features import FeatureEncoder


@partial(jax.jit,static_argnums=(0,1,4,5))
def physical_metrics(env,policy,state,key,horizon,gamma):
    from cora.benchmarks.simulation import simulate
    trace=simulate(env,policy,state,key,horizon,gamma)
    final=trace['final_state'].env_state
    goal_flags=jnp.concatenate((trace['states'].goal_reached,final.goal_reached[None]),axis=0)
    collision_flags=jnp.concatenate((trace['states'].move_term,final.move_term[None]),axis=0)
    achieved=goal_flags.any(0)
    first=jnp.where(achieved,jnp.argmax(goal_flags,axis=0),horizon)
    return {'goals_reached':achieved.sum(),'collisions':collision_flags.any(0).sum(),
            'mean_goal_time_censored':first.mean()*env._env.dt,'episode_steps':final.step}


class NativePartitionEnv(NativeOrganizationEnv):
    def __init__(self,context,horizon=100):
        if context not in ('isolated','coupled','misspecified'):
            raise ValueError('Expected isolated, coupled or misspecified native group context')
        self.domain='jaxnav';self.context=context;self.horizon=horizon
        size=(13,7) if context=='isolated' else (13,13)
        self._env=JaxNav(num_agents=6,act_type='Discrete',normalise_obs=True,max_steps=horizon,
                       map_params={'map_size':size,'fill':0.},lidar_num_beams=32,evaporating=True,
                       rew_lambda=0.,share_only_sparse=True)
        self.agents=list(self._env.agents);self.num_agents=6
        missions=tuple(f'navigation_goal_{i}' for i in range(6))
        roles=tuple(f'group_{i}_executor' for i in range(2))
        permissions=tuple(tuple(j//3==i for j in range(6)) for i in range(2))
        self.spec=OrganizationSpec(tuple(self.agents),missions,roles,permissions)
        self.initial=Organization(jnp.arange(6),jnp.repeat(jnp.arange(2),3),jnp.array(0))
        self.spec.validate(self.initial)
        self.swaps=tuple(pair for group in range(2) for pair in combinations(range(3*group,3*group+3),2))
        self.observation_length=int(np.prod(self._env.observation_space(self.agents[0]).shape))
        self.action_spaces={a:Discrete(15) for a in self.agents}
        self.observation_spaces={a:Box(-jnp.inf,jnp.inf,(self.observation_length+6,)) for a in self.agents}
        self.options={'groups':2,'agents_per_group':3,'physical_context':context,'evaporating':True,
                      'rew_lambda':0.,'share_only_sparse':True}

    def protocol_metadata(self):
        metadata=super().protocol_metadata()
        metadata['dependency_support']='two within-group influence blocks' if self.context in ('isolated','misspecified') else 'complete influence family'
        metadata['dependency_justification']='closed opaque rooms, local controllers ignoring rewards, individual termination' if self.context=='isolated' else 'complete model' if self.context=='coupled' else 'deliberately omitted cross-group influence in shared hall'
        return metadata

    def level(self,seed):
        # Geometry checks only, before any algorithm or return is evaluated.
        rng=np.random.default_rng(np.random.SeedSequence([seed,104,73]))
        positions=[];goals=[]
        for group in range(2):
            low=np.array([6*group+1.5,1.5]) if self.context=='isolated' else np.array([1.5,1.5])
            high=low+np.array([4.,4.]) if self.context=='isolated' else np.array([11.5,11.5])
            selected=[]
            for _ in range(6):
                for attempt in range(10000):
                    point=rng.uniform(low,high)
                    relevant=selected if self.context=='isolated' else positions+goals+selected
                    if all(np.linalg.norm(point-other)>1. for other in relevant):
                        selected.append(point);break
                else:raise RuntimeError('Could not sample a geometrically valid native level')
            positions.extend(selected[:3]);goals.extend(selected[3:])
        if self.context=='isolated':
            grid=np.zeros((7,13),np.int32);grid[:,[0,6,12]]=1;grid[[0,-1],:]=1
        else:
            grid=np.zeros((13,13),np.int32);grid[[0,-1],:]=1;grid[:,[0,-1]]=1
        instance=EnvInstance(agent_pos=jnp.asarray(positions,dtype=jnp.float32),
                             agent_theta=jnp.asarray(rng.uniform(-np.pi,np.pi,6),dtype=jnp.float32),
                             goal_pos=jnp.asarray(goals,dtype=jnp.float32),
                             map_data=jnp.asarray(grid),rew_lambda=jnp.array(.5))
        _,inner=self._env.set_env_instance(instance)
        return NativeState(inner,self.initial,inner.goal)


class NativePartitionTrial:
    def __init__(self,env,config,seed):
        self.env,self.config,self.seed=env,config,seed
        self.base=env.level(seed)
        # One slower controller per group, selected by seed without inspecting returns.
        caps=tuple(.5 if (i+seed)%3==0 else 1. for i in range(6))
        if not hasattr(env,'_partition_policy_cache'):env._partition_policy_cache={}
        if caps not in env._partition_policy_cache:env._partition_policy_cache[caps]=NativeFixedPolicy(env,caps,exploration=0.)
        self.policy=env._partition_policy_cache[caps]
        raw_interventions=env.candidates(self.base.organization)
        # Quotient equivalent atomic transactions before observing any outcomes.
        # Fixed controllers see the final organization only, not edit history.
        canonical={}
        for edit in raw_interventions:
            state=env.intervene(self.base,edit)[1]
            signature=(tuple(np.asarray(state.organization.assignments)),tuple(np.asarray(state.organization.roles)),int(state.organization.version))
            key=(sum(edit.bits),edit.bits)
            if signature not in canonical or key<canonical[signature][0]:canonical[signature]=(key,edit,state)
        entries=sorted(canonical.values(),key=lambda item:item[1].bits)
        interventions=[item[1] for item in entries]
        self.options=[item[2] for item in entries]
        self.catalogue_metadata={'syntactic_transactions':len(raw_interventions),'canonical_organizations':len(entries),
                                 'rule':'same final assignments, roles and version; cheapest transaction, lexicographic tie break'}
        bits=np.asarray([z.bits for z in interventions],int)
        edges=((0,1,2),(3,4,5)) if env.context in ('isolated','misspecified') else (tuple(range(6)),)
        family=FeatureEncoder.from_hyperedges(6,edges).family
        self.public=PublicProblem(f'native_partition_{env.context}',bits,config['swap_cost']*bits.sum(1),
                                  np.ones(len(bits),bool),family,config.get('telemetry_noise_std',0.),self.policy.version)
        self._states=jax.tree.map(lambda *xs:jnp.stack(xs),*self.options)
        self.executed_rollouts=0
        self.observation_records=[]
        self.experiment_return_cache={}
        self.logical_queries=0

    def start_method(self):
        """Keep each learner's experiment cache separate from evaluation and peers."""
        self.experiment_return_cache={}

    def many(self,indices,streams):
        values=np.asarray(native_values(self.env,self.policy,self._states,np.asarray(indices,np.int32),
                          np.asarray(streams,np.uint32),self.seed,self.config['horizon'],self.config['gamma']),float)
        self.executed_rollouts+=len(indices)
        return values

    def _observe(self,index,step,channel):
        cached=index in self.experiment_return_cache
        if not cached:self.experiment_return_cache[index]=float(self.many([index],[1000+step])[0])
        raw=self.experiment_return_cache[index];self.logical_queries+=1
        noise=float(np.random.default_rng(np.random.SeedSequence([self.seed,channel,step])).normal(scale=self.public.noise_scale))
        self.observation_records.append({'index':int(index),'step':int(step),'channel':channel,
                                         'native_return':raw,'telemetry_noise':noise,'observed_return':raw+noise})
        self.observation_records[-1]['cached_deterministic_return']=cached
        return raw+noise

    def observe(self,index,step):return self._observe(index,step,311)
    def observe_deployment(self,index,step):return self._observe(index,step,312)

    def reference(self):
        return np.array([self.many([index],[1000000])[0] for index in range(len(self.options))])

    def reference_metrics(self):
        return [{key:float(value) for key,value in physical_metrics(self.env,self.policy,state,
                  jax.random.fold_in(jax.random.PRNGKey(self.seed),1000000),self.config['horizon'],self.config['gamma']).items()}
                for state in self.options]

    def trace(self,index):
        from cora.benchmarks.simulation import simulate
        return simulate(self.env,self.policy,self.options[index],jax.random.fold_in(jax.random.PRNGKey(self.seed),3000000),self.config['horizon'],self.config['gamma'])

"""Broader native shared-space navigation with frozen local waypoint controllers.

Native physics/rewards are unchanged. Own localization and static map knowledge
are explicit controller inputs; no other agent pose is supplied to the policy.
Organizational selectors still see only public candidates/features/scalar returns.
"""
from dataclasses import dataclass
from itertools import combinations
import jax
import jax.numpy as jnp
import numpy as np
from jaxmarl.environments.jaxnav.jaxnav_env import JaxNav,EnvInstance,DISCRETE_ACTS
from jaxmarl.environments.spaces import Box,Discrete
from cora.organization import OrganizationSpec,Organization
from cora.features import FeatureEncoder
from cora.benchmarks.native_env import NativeState
from cora.benchmarks.native_partition import NativePartitionEnv,NativePartitionTrial,physical_metrics
from cora.benchmarks.native_fixed_campaign import native_values
from cora.benchmarks.problems import PublicProblem


@dataclass(eq=False)
class SharedLocalPolicy:
    env:object
    speed_caps:tuple
    exploration:float=0.
    version:str='shared-local-waypoint-v1'

    def initial_hidden(self):return jnp.zeros((self.env.num_agents,1))

    def act(self,obs,hidden,dones,key):
        keys=jax.random.split(key,self.env.num_agents);native=self.env._env
        observations=jnp.stack([obs[a] for a in self.env.agents])
        navigation=jnp.stack([obs['own_navigation'][a] for a in self.env.agents])
        def one(o,own,speed_cap,agent_key):
            pos,goal,theta=own[:2],own[2:4],own[4]
            target=goal
            if self.env.geometry=='doorway':
                gx,gy=self.env.gate
                going_right=(goal[0]>gx+.5)&(pos[0]<gx+1.4)
                going_left=(goal[0]<gx-.5)&(pos[0]>gx-1.4)
                aligned=jnp.abs(pos[1]-gy)<.45
                before=jnp.array([gx-.9,gy]);after=jnp.array([gx+1.9,gy])
                right_target=jnp.where(aligned,after,before)
                left_target=jnp.where(aligned,before,after)
                target=jnp.where(going_right,right_target,jnp.where(going_left,left_target,goal))
            direction=target-pos
            bearing=jnp.arctan2(jnp.sin(jnp.arctan2(direction[1],direction[0])-theta),jnp.cos(jnp.arctan2(direction[1],direction[0])-theta))
            lidar=(o[:native.lidar_num_beams]+.5)*native.lidar_max_range
            front=jnp.min(jnp.where(jnp.abs(native.lidar_angles)<.4,lidar,jnp.inf))
            left=jnp.mean(jnp.where((native.lidar_angles>.3)&(native.lidar_angles<1.2),lidar,0.))
            right=jnp.mean(jnp.where((native.lidar_angles<-.3)&(native.lidar_angles>-1.2),lidar,0.))
            avoidance=jnp.where(left>right,.5,-.5)
            turn=jnp.where((front<native.rad+.5)&(jnp.abs(bearing)<.2),avoidance,jnp.clip(1.5*bearing,-.5,.5))
            speed=jnp.where((front>native.rad+.3)&(jnp.abs(bearing)<.45),speed_cap,0.)
            desired=jnp.array([speed,turn]);action=jnp.argmin(jnp.sum((DISCRETE_ACTS-desired)**2,axis=1))
            coin,random=jax.random.split(agent_key);return jnp.where(jax.random.uniform(coin)<self.exploration,jax.random.randint(random,(),0,15),action)
        values=jax.vmap(one)(observations,navigation,jnp.asarray(self.speed_caps),keys)
        return {a:values[i] for i,a in enumerate(self.env.agents)},hidden


class NativeSharedEnv(NativePartitionEnv):
    def __init__(self,case,horizon):
        self.case=case;self.domain='jaxnav';self.context='shared';self.horizon=horizon
        self.geometry=case['geometry'];self.num_agents=case['agents'];self.per_group=self.num_agents//2
        if self.num_agents not in (6,8,12):raise ValueError('Supported physical populations: 6, 8, 12')
        width,height=case.get('map_size',[17,13]);self.gate=(width//2,6.+case.get('gate_width',1)/2)
        self._env=JaxNav(num_agents=self.num_agents,act_type='Discrete',normalise_obs=True,max_steps=horizon,
                        map_params={'map_size':(width,height),'fill':0.},lidar_num_beams=32,evaporating=True,
                        rew_lambda=0.,share_only_sparse=True)
        self.agents=list(self._env.agents);n=self.num_agents
        missions=tuple(f'navigation_goal_{i}' for i in range(n));roles=('group_0_executor','group_1_executor')
        permissions=tuple(tuple(j//self.per_group==g for j in range(n)) for g in range(2))
        self.spec=OrganizationSpec(tuple(self.agents),missions,roles,permissions)
        self.initial=Organization(jnp.arange(n),jnp.repeat(jnp.arange(2),self.per_group),jnp.array(0));self.spec.validate(self.initial)
        self.swaps=tuple(pair for g in range(2) for pair in combinations(range(g*self.per_group,g*self.per_group+3),2))
        self.observation_length=int(np.prod(self._env.observation_space(self.agents[0]).shape))
        self.action_spaces={a:Discrete(15) for a in self.agents};self.observation_spaces={a:Box(-jnp.inf,jnp.inf,(self.observation_length+n,)) for a in self.agents}
        self.options={'groups':2,'agents_per_group':self.per_group,'controllable_agents_per_group':3,'geometry':self.geometry,
                      'gate':self.gate,'gate_width':case.get('gate_width'),'evaporating':True,'rew_lambda':0.,'share_only_sparse':True,
                      'controller_inputs':'native local LiDAR, own position/heading/assigned goal, static gate knowledge; no other-agent poses'}
        self._shared_policy_cache={}

    def get_obs(self,state):
        result=super().get_obs(state)
        result['own_navigation']={a:jnp.concatenate((state.env_state.pos[i],state.env_state.goal[i],state.env_state.theta[i:i+1])) for i,a in enumerate(self.agents)}
        return result

    def level(self,seed):
        rng=np.random.default_rng(np.random.SeedSequence([seed,613,29]));width,height=self.case.get('map_size',[17,13]);grid=np.zeros((height,width),np.int32)
        grid[[0,-1],:]=1;grid[:,[0,-1]]=1
        if self.geometry=='doorway':grid[1:-1,width//2]=1;grid[6:6+self.case.get('gate_width',1),width//2]=0
        positions=[];goals=[];all_points=[]
        for kind,output in [('start',positions),('goal',goals)]:
            for i in range(self.num_agents):
                crossing=self.geometry in ('doorway','crossing')
                left=(i%2==0) if kind=='start' else (i%2!=0)
                if crossing:low=np.array([1.6,1.6]) if left else np.array([width//2+2.,1.6]);high=np.array([width//2-1.2,height-1.6]) if left else np.array([width-1.6,height-1.6])
                else:low=np.array([1.6,1.6]);high=np.array([width-1.6,height-1.6])
                for attempt in range(10000):
                    point=rng.uniform(low,high)
                    if all(np.linalg.norm(point-other)>.9 for other in all_points):output.append(point);all_points.append(point);break
                else:raise RuntimeError('Geometric sampling failed; retain and investigate seed')
        instance=EnvInstance(agent_pos=jnp.asarray(positions,jnp.float32),agent_theta=jnp.asarray(rng.uniform(-np.pi,np.pi,self.num_agents),jnp.float32),
                             goal_pos=jnp.asarray(goals,jnp.float32),map_data=jnp.asarray(grid),rew_lambda=jnp.array(0.))
        _,inner=self._env.set_env_instance(instance);return NativeState(inner,self.initial,inner.goal)

    def protocol_metadata(self):
        result=super().protocol_metadata();result['dependency_support']=self.case.get('model','full');result['dependency_justification']='complete causal family for shared physics; sparse supplied model is a deliberate misspecification stressor';return result


class NativeSharedTrial(NativePartitionTrial):
    def __init__(self,env,config,seed):
        self.env,self.config,self.seed=env,config,seed;self.base=env.level(seed)
        caps=tuple(.5 if (i%env.per_group+seed)%env.per_group==0 else 1. for i in range(env.num_agents))
        exploration=env.case.get('exploration',0.);policy_key=(caps,exploration)
        if policy_key not in env._shared_policy_cache:env._shared_policy_cache[policy_key]=SharedLocalPolicy(env,caps,exploration)
        self.policy=env._shared_policy_cache[policy_key];canonical={}
        edits=env.candidates(self.base.organization)
        for edit in edits:
            state=env.intervene(self.base,edit)[1];signature=(tuple(np.asarray(state.organization.assignments)),int(state.organization.version));key=(sum(edit.bits),edit.bits)
            if signature not in canonical or key<canonical[signature][0]:canonical[signature]=(key,edit,state)
        entries=sorted(canonical.values(),key=lambda e:e[1].bits);self.options=[e[2] for e in entries];bits=np.asarray([e[1].bits for e in entries])
        self.catalogue_metadata={'syntactic_transactions':len(edits),'canonical_organizations':len(entries),'controlled_agents':6,'total_agents':env.num_agents}
        edges=((0,1,2),(3,4,5)) if env.case.get('model')=='omitted' else (tuple(range(6)),)
        family=FeatureEncoder.from_hyperedges(6,edges).family;self.telemetry_sigma=env.case.get('telemetry_noise_std',config['telemetry_noise_std'])
        self.native_range=(-4.-.01*sum(config['gamma']**t for t in range(config['horizon'])),4.)
        sigma_native=(self.native_range[1]-self.native_range[0])/2 if exploration>0 else 0.
        sigma=float(np.hypot(sigma_native,self.telemetry_sigma))
        self.public=PublicProblem(env.case['id'],bits,config['swap_cost']*bits.sum(1),np.ones(len(bits),bool),family,sigma,self.policy.version)
        self._states=jax.tree.map(lambda *xs:jnp.stack(xs),*self.options);self.executed_rollouts=0;self.logical_queries=0;self.observation_records=[];self.experiment_return_cache={}

    def _observe(self,index,step,channel):
        # Pure deterministic simulation memoization is private to this method;
        # oracle references are never consulted. Stochastic episodes cannot cache.
        cached=self.policy.exploration==0 and index in self.experiment_return_cache
        if cached:raw=self.experiment_return_cache[index]
        else:
            raw=float(self.many([index],[channel*100000+step])[0])
            if self.policy.exploration==0:self.experiment_return_cache[index]=raw
        self.logical_queries+=1
        if not self.native_range[0]-1e-5<=raw<=self.native_range[1]+1e-5:raise RuntimeError('Native sparse return violated declared bounded range')
        noise=float(np.random.default_rng(np.random.SeedSequence([self.seed,channel,step])).normal(scale=self.telemetry_sigma))
        self.observation_records.append({'index':int(index),'step':int(step),'channel':channel,'native_return':raw,'telemetry_noise':noise,'outcome':raw+noise,'cached_deterministic_return':cached})
        return raw+noise

    def references(self):
        repetitions=self.config.get('reference_repetitions',64) if self.policy.exploration>0 else 1
        streams=np.arange(1000000,1000000+repetitions,dtype=np.uint32)
        summaries=[]
        for index in range(len(self.options)):
            out=reference_summaries(self.env,self.policy,self._states,np.full(repetitions,index,dtype=np.int32),streams,self.seed,self.config['horizon'],self.config['gamma'])
            summaries.append({key:np.asarray(value,float) for key,value in out.items()});self.executed_rollouts+=repetitions
        samples=np.array([entry['return'] for entry in summaries])
        means=samples.mean(1);se=samples.std(1,ddof=1)/np.sqrt(repetitions) if repetitions>1 else np.zeros(len(means))
        metrics=[{key:float(entry[key].mean()) for key in ('goals_reached','collisions','mean_goal_time_censored')} for entry in summaries]
        return means,se,samples,metrics



from functools import partial
@partial(jax.jit,static_argnums=(0,1,6,7))
def reference_summaries(env,policy,states,indices,streams,seed,horizon,gamma):
    from cora.benchmarks.simulation import simulate
    selected=jax.tree.map(lambda x:x[indices],states)
    def one(state,stream):
        trace=simulate(env,policy,state,jax.random.fold_in(jax.random.PRNGKey(seed),stream),horizon,gamma)
        final=trace['final_state'].env_state
        goal=jnp.concatenate((trace['states'].goal_reached,final.goal_reached[None]),0)
        collision=jnp.concatenate((trace['states'].move_term,final.move_term[None]),0)
        achieved=goal.any(0);first=jnp.where(achieved,jnp.argmax(goal,0),horizon)
        return {'return':trace['return'],'goals_reached':achieved.sum(),'collisions':collision.any(0).sum(),
                'mean_goal_time_censored':first.mean()*env._env.dt}
    return jax.vmap(one)(selected,streams)

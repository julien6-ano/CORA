"""Fresh native continuations, with bounded-return public observations.

No hidden reference bank enters a selector. BRASIER is a pinned private source
snapshot; its historical banks are never reused as independent new scenes.
"""
from functools import partial
from pathlib import Path
import importlib
import os
import sys
import numpy as np
from cora.server.storage import ROOT,read_json,digest,atomic_json,seal,verify_unit


def load_brasier():
    external=os.environ.get('CORA_BRASIER_DIR')
    if external:
        from .brasier_external import load_external_brasier
        return load_external_brasier(external)
    root=ROOT/'third_party/brasier'
    if not (root/'CORA_PROVENANCE.json').is_file():
        raise FileNotFoundError('BRASIER snapshot missing; set CORA_BRASIER_DIR to a verified external checkout')
    provenance=read_json(root/'CORA_PROVENANCE.json')
    for name,expected in provenance['files'].items():
        if digest(root/name)!=expected:raise ValueError('BRASIER dependency differs from pinned source: '+name)
    path=root/'src'
    if str(path) not in sys.path:sys.path.insert(0,str(path))
    module=importlib.import_module('brasier')
    if not Path(module.__file__).resolve().is_relative_to(path.resolve()):raise ValueError('A different BRASIER dependency was already imported')
    return module


def hoeffding_radius(low,high,n,delta):
    if not np.isfinite([low,high]).all() or low>=high or type(n) is not int or n<1 or not 0<delta<1:raise ValueError('Established finite range, positive n and delta required')
    return float((high-low)*np.sqrt(np.log(2/delta)/(2*n)))


class NativeAdapter:
    def __init__(self,profile,config,seed):
        import jax
        from cora.constrained.features import BlockFeatures
        from cora.reconfiguration.paths import block_moves,shortest_plans
        self.profile,self.config,self.seed=profile,config,seed
        self.domain=profile['domain'];self.gamma=config['gamma'];self.horizon=config['horizon'][self.domain]
        if self.domain=='jaxnav':
            from cora.constrained.trials import PhysicalTrial
            cfg={'horizon':self.horizon,'gamma':self.gamma,'telemetry_noise_std':.5,'swap_cost':config['edit_cost'],'chunk_steps':config['chunk_steps']}
            p={'blocks':2,'scene':profile['context'],'controller':profile['controller']}
            self.native=PhysicalTrial(p,cfg,seed);self.env=self.native.env;self.states=tuple(self.native.states)
            self.features=self.native.public.features;self.baseline=self.native.public.noop
            self.assignments=np.array([s.organization.assignments for s in self.native.options])
            env=self.env._env
            from jaxmarl.environments.jaxnav.jaxnav_env import discrete_act_map
            import jax.numpy as jnp
            angular=float(np.abs(np.asarray(discrete_act_map(jnp.arange(15))).reshape(15,2)[:,1]).max())
            one=max(abs(float(env.goal_rew)),abs(float(env.weight_g))*float(env.dt)*max(abs(float(env.min_v)),abs(float(env.max_v))))
            one+=abs(float(env.coll_rew))+abs(float(env.weight_w))*angular+abs(float(env.dt_rew))+abs(float(env.lidar_rew))
            bound=2*one*sum(self.gamma**t for t in range(self.horizon))
            self.low,self.high=-bound,bound
            self.bound_provenance={'derivation':'reverse triangle displacement bound; discrete angular action bound; sum of absolute reward components; conservative factor two for sparse/dense sharing',
                'per_step_absolute_bound':2*one,'source':'JaxNav.update_state/compute_reward/step_env','formal_floating_point_verification':False}
        elif self.domain=='brasier':
            load_brasier()
            from dataclasses import replace
            from brasier.cora_bridge import build,SCENARIOS
            from brasier.policies import ScriptedTeam
            scenario=replace(SCENARIOS[profile['context']],territory_seed=seed,edit_cost=config['edit_cost'])
            scenario=replace(scenario,env={**scenario.env,'horizon':self.horizon})
            self.native=build(scenario);self.env=self.native.env;self.policy=ScriptedTeam(self.env)
            self.assignments=self.native.catalogue;self.baseline=self.native.baseline
            # Reference-code groups from actual assignment entities, with the
            # status quo local state zero; never infer state ordering from IDs.
            locals=[]
            for block in self.native.spec.blocks():
                items=[tuple(row[list(block)]) for row in self.assignments];origin=items[self.baseline]
                choices=[origin]+sorted(set(items)-{origin});locals.append([choices.index(v) for v in items])
            self.states=tuple(map(tuple,np.array(locals).T));self.features=BlockFeatures((6,6)).matrix(self.states)
            cfg=self.env.config
            # A conservative per-step bound avoids assuming telescoping under
            # discounting. Damage in [0, area*max value]; one crash/POI per drone.
            maximum=float(np.max(np.asarray(self.env.values)))*self.env.h*self.env.w
            maximum=float(np.asarray(self.env.values)[np.asarray(self.env.map_pool['terrain'])[0]].sum())
            if min(cfg.reward_scale,cfg.crash_penalty,cfg.poi_cost)<0:raise ValueError('Nonnegative damage/crash/POI penalties required for BRASIER bound')
            bound=cfg.reward_scale*maximum+cfg.crash_penalty*cfg.n_drones+cfg.poi_cost*cfg.n_drones*self.horizon
            self.low,self.high=-bound,0.
            self.bound_provenance={'derivation':'nonnegative damage increments telescope to at most total terrain value; each drone crashes at most once; at most horizon*D new POIs; discount cannot increase nonnegative penalties',
                'maximum_weighted_damage':maximum,'source':'BRASIER.step_env monotone fuel consumption and reward; map fixed per territory','formal_floating_point_verification':False}
        else:raise ValueError('Unsupported native domain')
        # All catalogue entries are already normatively checked. Primitive
        # changes act on a single group and preserve every intermediate norm.
        from .paths import Edge
        edges=[Edge(move.source,move.target,
                    config['edit_cost']*float(np.count_nonzero(
                        self.assignments[move.source]!=self.assignments[move.target])))
               for move in block_moves(self.states,1)]
        routes=shortest_plans(len(self.states),edges,self.baseline)
        self.costs=routes['costs']/(self.high-self.low);self.targets=tuple(map(int,routes['reachable']))
        self.edges=edges;self.routes=routes
        self.experiments=tuple(range(len(self.states)))
        if len(self.states)>256:raise ValueError('Explicit certificate catalogue limit exceeded')

    def public_metadata(self):
        return {'domain':self.domain,'context':self.profile['context'],'controller':self.profile['controller'],
            'instance_seed':self.seed,'states':[list(s) for s in self.states],'assignments':self.assignments.tolist(),
            'features':self.features.tolist(),'baseline':self.baseline,'targets':list(self.targets),
            'experiment_indices':list(self.experiments),'deployment_costs':self.costs.tolist(),'organization_view':self.organization_view(),
            'return_range':[self.low,self.high],'bound_provenance':self.bound_provenance,
            'value_transform':'(raw_return-low)/(high-low); no clipping; known affine transformation of objective and deployment costs',
            'noise_proxy_normalized':.5,'noise_proxy_established':True,'noise_proxy_provenance':'Hoeffding lemma for the derived normalized [0,1] return range; not calibrated variance','structural_bound_established':False,'horizon':self.horizon,'gamma':self.gamma,
            'edges':[[e.source,e.target,e.cost] for e in self.edges],'edit_semantics':'one group atomic commitment change before fixed continuation'}

    def organization_view(self):
        if self.domain=='jaxnav':
            spec=self.env.spec
            return {'roles':list(spec.role_names),'agent_roles':np.asarray(self.env.initial.roles).tolist(),
                'role_groups':[0,0,1,1],'agent_groups':[0,0,0,1,1,1],
                'permissions':[[f'goal_{m}' for m,v in enumerate(row) if v] for row in spec.permissions],
                'assignments':[[f'goal_{m}' for m in row] for row in self.assignments]}
        return {'roles':['north_scout','north_crew','south_scout','south_crew'],
            'agent_roles':[0,0,2,2,1,3],'role_groups':[0,0,1,1],'agent_groups':[0,0,1,1,0,1],
            'permissions':[['patrol_0','patrol_1'],['intervene_0','intervene_1','roam'],['patrol_2','patrol_3'],['intervene_2','intervene_3','roam']],
            'assignments':[[('patrol_'+str(m)) if i<4 else ('roam' if m==self.env.roam else 'intervene_'+str(m)) for i,m in enumerate(row)] for row in self.assignments]}

    def record(self,folder,index,key,phase):
        import jax
        from cora.server.episodes import record_episode
        folder=Path(folder)
        if type(index) is not int or not 0<=index<len(self.states):raise ValueError('Invalid organization index')
        metadata={'phase':phase,'organization_index':index,'local_states':list(self.states[index]),
                  'assignments':self.assignments[index].tolist(),'instance_seed':self.seed,'domain':self.domain}
        if self.domain=='jaxnav':
            self.native.assert_query(index,phase)
            result=record_episode(folder,self.env,self.native.policy,self.native.options[index],key,self.horizon,self.gamma,metadata,self.config['chunk_steps'])
        else:
            self.native.spec.validate(self.assignments[index]);result=self._record_brasier(folder,index,key,metadata)
        raw=result['return'];value=(raw-self.low)/(self.high-self.low)
        if not 0.<=value<=1.:raise ValueError('Physical return violates derived range; do not certify or silently clip')
        return float(value),result

    def _record_brasier(self,folder,index,key,metadata):
        import jax
        import jax.numpy as jnp
        from cora.server.episodes import flatten,save_arrays
        if (folder/'COMPLETED.json').exists():return verify_unit(folder)
        if folder.exists() and any(folder.iterdir()):raise ValueError('Unsealed episode needs a new attempt ID')
        folder.mkdir(parents=True,exist_ok=True)
        k0,key=jax.random.split(key);_,state=self.env.reset(k0)
        d=self.env.config.n_drones;a=self.assignments[index]
        _,state=self.env.reassign(state,a[:d],a[d:]);hidden=self.policy.init(state)
        atomic_json(folder/'episode.json',{'metadata':metadata,'horizon':self.horizon,'gamma':self.gamma,'initial_prng_key':np.asarray(k0).tolist(),
            'semantics':'pre-transition state/observation/action and actual reward/done/info; no automatic reset; masked after termination'})
        save_arrays(folder/'initial.npz',flatten(state));total=0.;chunks=[];carry=(state,hidden,key,jnp.array(True))
        for start in range(0,self.horizon,self.config['chunk_steps']):
            steps=min(self.config['chunk_steps'],self.horizon-start)
            carry,trace=_brasier_block(self.env,self.policy,carry,steps)
            arrays=flatten(trace);name=f'chunk_{start:06d}.npz';save_arrays(folder/name,arrays)
            total+=float(np.asarray(trace['mean_reward'])@(self.gamma**np.arange(start,start+steps)))
            chunks.append({'file':name,'start':start,'steps':steps,'sha256':digest(folder/name)})
            atomic_json(folder/'chunks.json',{'chunks':chunks,'recorded_steps':start+steps,'complete':False})
        final=carry[0];save_arrays(folder/'final.npz',flatten(final))
        atomic_json(folder/'chunks.json',{'chunks':chunks,'recorded_steps':self.horizon,'complete':True})
        metrics={k:float(v) for k,v in self.env.metrics(final).items()}
        result={'return':total,'steps':self.horizon,'metadata':metadata,'metrics':metrics}
        seal(folder,result);return result


# Import JAX lazily at first native use; offline analysis imports no physics.
def _brasier_block(env,policy,carry,steps):
    import jax
    import jax.numpy as jnp
    def body(c,_):
        state,hidden,key,alive=c;key,ka,ks=jax.random.split(key,3)
        obs=env.get_obs(state);actions,newhidden=policy(ka,state,hidden)
        _,new,rewards,dones,info=env.step_env(ks,state,actions)
        new=jax.tree.map(lambda a,b:jnp.where(alive,a,b),new,state)
        reward=rewards[env.agents[0]]*alive
        trace={'state':state,'observations':obs,'actions':actions,'rewards':rewards,'dones':dones,'info':info,
               'mean_reward':reward,'alive':alive,'hidden_before':hidden,'hidden_after':newhidden,'action_key':ka,'transition_key':ks}
        return (new,newhidden,key,alive & ~dones['__all__']),trace
    # Cache the compiled closure on the fixed controller, not every episode.
    if not hasattr(policy,'_cora_record_block'):
        policy._cora_record_block=jax.jit(lambda carry,steps:jax.lax.scan(body,carry,None,steps),static_argnums=1)
    return policy._cora_record_block(carry,steps)

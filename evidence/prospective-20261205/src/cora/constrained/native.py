"""Native JaxNav with every actor's mission commitment reconfigurable.

Only organizational admissibility and initial instances are supplied. Upstream
JaxNav transitions/rewards and the existing local steering law are unchanged.
"""
from itertools import permutations,combinations
from types import SimpleNamespace
import jax.numpy as jnp
import numpy as np
from jaxmarl.environments.jaxnav.jaxnav_env import JaxNav,EnvInstance
from jaxmarl.environments.spaces import Box,Discrete
from cora.organization import Organization,OrganizationSpec
from cora.benchmarks.native_env import NativeState
from cora.benchmarks.native_shared import NativeSharedEnv,SharedLocalPolicy
from .constraints import FactorCatalogue,CountConstraint

PERMUTATIONS=tuple(permutations(range(3)))


def commitment_constraints(blocks):
    # The qualified role's holder is the first agent in each triad. At least
    # one such holder must cover local mission 0. Mission 2 reservations by
    # that role draw on one shared resource, with capacity one.
    coverage=tuple(int(p[0]==0) for p in PERMUTATIONS)
    reservation=tuple(int(p[0]==2) for p in PERMUTATIONS)
    return FactorCatalogue((6,)*blocks,counts=(
        CountConstraint((coverage,)*blocks,1,blocks,'qualified_mission_coverage'),
        CountConstraint((reservation,)*blocks,0,1,'shared_resource_reservations')))


class ConstrainedJaxNav(NativeSharedEnv):
    def __init__(self,blocks,scene='shared',horizon=120):
        if blocks not in (2,3,4) or scene not in ('isolated','shared'):raise ValueError('Two/three/four triads and isolated/shared scene required')
        n=3*blocks;self.blocks=blocks;self.num_agents=n;self.domain='jaxnav';self.context='nonrectangular';self.horizon=horizon
        self.geometry='doorway' if scene=='shared' else 'hall';self.scene=scene
        size=(17,max(13,3*blocks+5)) if scene=='shared' else (6*blocks+1,7)
        self.case={'id':f'{scene}_{n}_all_editable','geometry':self.geometry,'agents':n,'map_size':size,'gate_width':1}
        self.gate=(size[0]//2,6.5)
        self._env=JaxNav(num_agents=n,act_type='Discrete',normalise_obs=True,max_steps=horizon,
                        map_params={'map_size':size,'fill':0.},lidar_num_beams=32,evaporating=True,
                        rew_lambda=0.,share_only_sparse=True)
        self.agents=list(self._env.agents)
        names=tuple(f'group_{g}_{kind}' for g in range(blocks) for kind in ('qualified','executor'))
        permissions=tuple(tuple(j//3==g for j in range(n)) for g in range(blocks) for _ in range(2))
        self.spec=OrganizationSpec(tuple(self.agents),tuple(f'navigation_goal_{j}' for j in range(n)),names,permissions)
        roles=jnp.asarray([2*g+(i!=0) for g in range(blocks) for i in range(3)],jnp.int32)
        self.initial=Organization(jnp.arange(n),roles,jnp.array(0));self.spec.validate(self.initial)
        self.constraints=commitment_constraints(blocks)
        self.swaps=tuple(pair for g in range(blocks) for pair in combinations(range(3*g,3*g+3),2))
        self.observation_length=int(np.prod(self._env.observation_space(self.agents[0]).shape))
        self.action_spaces={a:Discrete(15) for a in self.agents}
        self.observation_spaces={a:Box(-jnp.inf,jnp.inf,(self.observation_length+n,)) for a in self.agents}
        self.options={'groups':blocks,'agents_per_group':3,'controllable_agents':n,'total_agents':n,
                      'controller_inputs':'native local LiDAR, own pose/goal, declared static map/gate',
                      'constraints':'qualified coverage >=1; shared resource reservations <=1',
                      'commitment_semantics':'atomic final entity; role permissions fixed'}

    def level(self,seed):
        if self.scene=='shared':return NativeSharedEnv.level(self,seed)
        rng=np.random.default_rng(np.random.SeedSequence([seed,217,19]));width,height=self.case['map_size']
        grid=np.zeros((height,width),np.int32);grid[[0,-1],:]=1;grid[:,::6]=1
        positions=[];goals=[]
        for g in range(self.blocks):
            points=[]
            for _ in range(6):
                for attempt in range(10000):
                    p=rng.uniform([6*g+1.5,1.5],[6*g+4.5,5.5])
                    if all(np.linalg.norm(p-q)>.9 for q in points):points.append(p);break
                else:raise RuntimeError('Geometry sampling failed; retain failed seed')
            positions.extend(points[:3]);goals.extend(points[3:])
        instance=EnvInstance(agent_pos=jnp.asarray(positions,jnp.float32),agent_theta=jnp.asarray(rng.uniform(-np.pi,np.pi,self.num_agents),jnp.float32),
                             goal_pos=jnp.asarray(goals,jnp.float32),map_data=jnp.asarray(grid),rew_lambda=jnp.array(0.))
        _,inner=self._env.set_env_instance(instance);return NativeState(inner,self.initial,inner.goal)

    def organization_state(self,base,local):
        if not self.constraints.validate(local):raise ValueError('Normatively forbidden commitment')
        assignments=jnp.asarray([3*g+i for g,s in enumerate(local) for i in PERMUTATIONS[s]],jnp.int32)
        org=self.initial.replace(assignments=assignments,version=jnp.array(int(any(local))));self.spec.validate(org)
        return base.replace(organization=org,env_state=base.env_state.replace(goal=base.mission_goals[assignments]))

    def policy(self,base,controller='current'):
        caps=tuple(.5 if i%3==0 else 1. for i in range(self.num_agents))
        if controller=='current':
            if not hasattr(self,'_current_policy'):self._current_policy=SharedLocalPolicy(self,caps,0.,'nonrectangular-fixed-local-v2')
            return self._current_policy
        if controller=='astar':
            from cora.server.path_policy import astar_policy
            return astar_policy(self,caps,base)
        raise ValueError('Unknown fixed controller')

    def protocol_metadata(self):
        return {'domain':'native_jaxnav','scene':self.scene,'agents':self.num_agents,
                'editable_agents':self.num_agents,'native_physics_modified':False,**self.options}

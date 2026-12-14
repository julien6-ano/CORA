"""Reusable local-observation controllers; no optimization or privileged state.

JaxNav uses goal bearing and LiDAR with heterogeneous speed limits. SMAX uses
the upstream heuristic and prioritizes the enemy specified by the mission hint.
Controllers are shared by every organizational decision method.
"""
from dataclasses import dataclass
import jax
import jax.numpy as jnp


@dataclass(eq=False)
class NativeFixedPolicy:
    env: object
    speed_caps: tuple
    exploration: float = .03
    name: str = 'fixed_local'
    version: str = 'native-fixed-local-v1'

    def __post_init__(self):
        if self.env.domain not in ('jaxnav','smax'):
            raise ValueError('Fixed local controller supports JaxNav and SMAX')
        if len(self.speed_caps)!=self.env.num_agents or not 0<=self.exploration<=1:
            raise ValueError('Invalid controller capability or exploration')
        if self.env.domain=='smax':
            from jaxmarl.environments.smax.heuristic_enemy import create_heuristic_policy
            self._heuristic=jax.vmap(create_heuristic_policy(self.env._env._env,0))

    def initial_hidden(self):
        if self.env.domain=='smax':
            from jaxmarl.environments.smax.heuristic_enemy import get_heuristic_policy_initial_state
            h=get_heuristic_policy_initial_state()
            return jax.tree.map(lambda x:jnp.stack([x]*self.env.num_agents),h)
        return jnp.zeros((self.env.num_agents,1))

    def act(self,obs,hidden,dones,key):
        keys=jax.random.split(key,self.env.num_agents)
        if self.env.domain=='smax':
            native=self.env._env._env
            arr=jnp.stack([obs[a][:self.env.observation_length] for a in self.env.agents])
            actions,hidden=self._heuristic(keys,hidden,arr)
            unit_features=len(native.unit_features)
            first_enemy=(native.num_allies-1)*unit_features
        result={}
        for i,a in enumerate(self.env.agents):
            o=obs[a];mission=jnp.argmax(o[-self.env.num_agents:])
            if self.env.domain=='jaxnav':
                native=self.env._env;n=native.lidar_num_beams
                bearing=o[n+3]*jnp.pi
                lidar=(o[:n]+.5)*native.lidar_max_range
                front=jnp.min(jnp.where(jnp.abs(native.lidar_angles)<.4,lidar,jnp.inf))
                speed=self.speed_caps[i]*jnp.maximum(0,jnp.cos(bearing))
                speed=jnp.where((front>native.rad+.25)&(jnp.abs(bearing)<.45),speed,0.)
                turn=jnp.clip(1.5*bearing,-.5,.5)
                from jaxmarl.environments.jaxnav.jaxnav_env import DISCRETE_ACTS
                distances=jnp.sum((DISCRETE_ACTS-jnp.array([speed,turn]))**2,axis=1)
                action=jnp.argmin(distances)
                legal=jnp.ones(15,bool)
            else:
                preferred=mission%native.num_enemies
                attack=preferred+native.num_movement_actions
                legal=obs['action_masks'][a].astype(bool)
                action=jnp.where(legal[attack],attack,actions[i])
                enemy=jax.lax.dynamic_slice(o,(first_enemy+preferred*unit_features,),(unit_features,))
                visible=enemy[0]>0
                movement=jnp.argmax(jnp.array([[0.,1.],[1.,0.],[0.,-1.],[-1.,0.]])@enemy[1:3])
                # Mission priority changes navigation only when no attack is available.
                action=jnp.where(visible&~jnp.any(legal[native.num_movement_actions:]),movement,action)
                action=jnp.where(legal[action],action,jnp.argmax(legal))
            coin_key,random_key=jax.random.split(keys[i])
            random_action=jax.random.categorical(random_key,jnp.where(legal,0.,-jnp.inf))
            result[a]=jnp.where(jax.random.uniform(coin_key)<self.exploration,random_action,action)
        return result,hidden

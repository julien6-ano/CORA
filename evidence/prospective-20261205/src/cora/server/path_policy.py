"""Alternative fixed A* waypoint controller; native dynamics remain unchanged."""
import heapq
from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
from cora.benchmarks.native_shared import SharedLocalPolicy


def path(grid, start, goal):
    """Eight-connected A*, no corner cutting; deterministic tie breaking."""
    start, goal = tuple(start), tuple(goal)
    queue = [(0., 0., start)];parent = {};best = {start: 0.}
    while queue:
        _, distance, node = heapq.heappop(queue)
        if distance != best[node]:
            continue
        if node == goal:
            route = [node]
            while node != start:
                node = parent[node];route.append(node)
            return list(reversed(route))
        y, x = node
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                ny,nx=y+dy,x+dx
                if not (dy or dx) or not (0<=ny<grid.shape[0] and 0<=nx<grid.shape[1]) or grid[ny,nx]:
                    continue
                if dy and dx and (grid[y,nx] or grid[ny,x]):
                    continue
                value = distance + np.hypot(dy,dx);nxt=(ny,nx)
                if value < best.get(nxt, float('inf')):
                    best[nxt]=value;parent[nxt]=node
                    heapq.heappush(queue,(value+np.hypot(ny-goal[0],nx-goal[1]),value,nxt))
    return []


class AstarPolicy:
    version = 'static-astar-local-steering-v1'
    exploration = 0.
    def __init__(self, env, speed_caps):
        self.env=env;self.speed_caps=speed_caps
        proxy=SimpleNamespace(_env=env._env,agents=env.agents,num_agents=env.num_agents,geometry='hall')
        self.steering=SharedLocalPolicy(proxy,speed_caps,0.)
    def initial_hidden(self):
        return {'table':jnp.asarray(self.table),'goals':jnp.asarray(self.goals)}
    def act(self, obs, hidden, dones, key):
        own=jnp.stack([obs['own_navigation'][a] for a in self.env.agents])
        ids=jnp.argmin(jnp.sum((own[:,None,2:4]-hidden['goals'][None])**2,axis=-1),axis=1)
        x=jnp.clip(jnp.floor(own[:,0]).astype(int),0,hidden['table'].shape[2]-1)
        y=jnp.clip(jnp.floor(own[:,1]).astype(int),0,hidden['table'].shape[1]-1)
        target=hidden['table'][ids,y,x]
        navigation={a:own[i].at[2:4].set(target[i]) for i,a in enumerate(self.env.agents)}
        actions,_=self.steering.act({**obs,'own_navigation':navigation},jnp.zeros((self.env.num_agents,1)),dones,key)
        return actions,hidden


def astar_policy(env, caps, state):
    if not hasattr(env,'_astar_cache'):
        env._astar_cache={}
    if caps not in env._astar_cache:
        env._astar_cache[caps]=AstarPolicy(env,caps)
    policy=env._astar_cache[caps];grid=np.asarray(state.env_state.map_data,bool)
    goals=np.asarray(state.mission_goals)
    table=np.broadcast_to(goals[:,None,None,:],(len(goals),*grid.shape,2)).copy()
    for j,goal in enumerate(goals):
        cell=tuple(np.floor(goal)[::-1].astype(int))
        for y,x in zip(*np.where(~grid)):
            route=path(grid,(int(y),int(x)),cell)
            if len(route)>1:
                ny,nx=route[1];table[j,y,x]=[nx+.5,ny+.5]
    policy.table=table;policy.goals=goals
    return policy

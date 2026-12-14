"""Classical shortest paths over explicitly admissible organizational states.

Edits occur with behavioral continuation suspended. If physical time or hidden
controller memory changes during an edit sequence, terminal-entity valuation
is invalid and the caller must use a history-dependent model instead.
"""
from dataclasses import dataclass
from heapq import heappop,heappush
import math
import numpy as np


@dataclass(frozen=True)
class Edge:
    source: int
    target: int
    cost: float


def shortest_plans(count,edges,initial):
    if (type(count) is not int or count<1 or not isinstance(initial,(int,np.integer))
            or isinstance(initial,(bool,np.bool_)) or not 0<=initial<count):raise ValueError('Valid initial entity required')
    initial=int(initial)
    outgoing=[[] for _ in range(count)]
    for e in edges:
        if (not isinstance(e.source,(int,np.integer)) or isinstance(e.source,(bool,np.bool_))
                or not isinstance(e.target,(int,np.integer)) or isinstance(e.target,(bool,np.bool_))
                or not 0<=e.source<count or not 0<=e.target<count
                or not math.isfinite(e.cost) or e.cost<0):raise ValueError('Admissible endpoints and known nonnegative costs required')
        outgoing[e.source].append(e)
    distances=np.full(count,np.inf);distances[initial]=0.;parents=[None]*count;queue=[(0.,initial)]
    while queue:
        cost,u=heappop(queue)
        if cost!=distances[u]:continue
        for e in sorted(outgoing[u],key=lambda e:(e.target,e.cost)):
            value=cost+e.cost
            if value<distances[e.target]:
                distances[e.target]=value;parents[e.target]=u;heappush(queue,(value,e.target))
    plans=[]
    for target in range(count):
        if not np.isfinite(distances[target]):plans.append(None);continue
        path=[target]
        while path[-1]!=initial:path.append(parents[path[-1]])
        plans.append(list(reversed(path)))
    return {'costs':distances,'plans':plans,'reachable':np.flatnonzero(np.isfinite(distances)),
            'semantics':'guarded edits before continuation; every intermediate entity is in the supplied admissible catalogue',
            'algorithm':'Dijkstra; classical, no new shortest-path claim'}


def block_moves(states,max_changed_blocks=1,unit_cost=1.):
    """Public primitive catalogue: changes in at most the declared block count.

    States have already passed the normative compiler. A multi-block move is
    authorized only when explicitly included by max_changed_blocks; it is
    never invented to bypass an unreachable component.
    """
    states=tuple(map(tuple,states))
    if not states or len(set(states))!=len(states) or len({len(s) for s in states})!=1:raise ValueError('Unique same-sized admissible entities required')
    if type(max_changed_blocks) is not int or max_changed_blocks<1 or not np.isfinite(unit_cost) or unit_cost<0:raise ValueError('Explicit move scope and nonnegative cost required')
    # Non-reflexive labels (such as NaN) do not obey signature equality;
    # retain the original pairwise semantics for those unusual inputs.
    if max_changed_blocks == 1 and all(value == value for state in states for value in state):
        # Two states form a single-block edit exactly when deleting one
        # coordinate makes their remaining coordinates equal. Index those
        # signatures instead of comparing every pair of catalog entries.
        buckets = {}
        for i, state in enumerate(states):
            for block in range(len(state)):
                signature = (block, state[:block] + state[block + 1:])
                buckets.setdefault(signature, []).append(i)
        edges = []
        for i, state in enumerate(states):
            neighbors = set()
            for block in range(len(state)):
                signature = (block, state[:block] + state[block + 1:])
                neighbors.update(buckets[signature])
            neighbors.discard(i)
            edges.extend(Edge(i, j, float(unit_cost)) for j in sorted(neighbors))
        return edges
    edges=[]
    for i,a in enumerate(states):
        for j,b in enumerate(states):
            changed=sum(x!=y for x,y in zip(a,b))
            if 0<changed<=max_changed_blocks:edges.append(Edge(i,j,float(unit_cost*changed)))
    return edges

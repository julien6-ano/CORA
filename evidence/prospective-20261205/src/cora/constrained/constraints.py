"""Exact finite factor elimination, including deterministic counting auxiliaries.

Width/cell limits are checked before allocating a clique. No sampling or
optimization fallback replaces an unsupported exact operation.
"""
from dataclasses import dataclass
from itertools import product,combinations
import math
import random
import numpy as np


class UnsupportedGraph(ValueError):
    def __init__(self,width,entries):
        self.width,self.entries=width,entries
        super().__init__(f'Exact elimination unsupported: induced width={width}, clique entries={entries}')


@dataclass(frozen=True)
class Factor:
    scope: tuple[int,...]
    table: np.ndarray
    def __post_init__(self):
        if tuple(sorted(set(self.scope)))!=self.scope:raise ValueError('Sorted unique factor scope required')
        a=np.array(self.table,float,copy=True)
        if a.ndim!=len(self.scope) or np.isnan(a).any() or np.isposinf(a).any():raise ValueError('Malformed factor')
        a.flags.writeable=False;object.__setattr__(self,'table',a)


@dataclass(frozen=True)
class CountConstraint:
    contributions: tuple[tuple[int,...],...]
    minimum: int
    maximum: int
    name: str='count'


def _aligned(table,scope,union,domains):
    return table.reshape(tuple(domains[v] if v in scope else 1 for v in union))


class FactorCatalogue:
    def __init__(self,domains,factors=(),counts=(),max_width=4,max_entries=2_000_000):
        self.base_domains=tuple(domains);self.domains=list(domains);self.factors=list(factors)
        self.base_factors=tuple(factors);self.counts=tuple(counts)
        if any(any(v>=len(domains) for v in f.scope) for f in factors):raise ValueError("Public constraints must involve base blocks only")
        self.max_width=max_width;self.max_entries=max_entries
        if not domains or any(type(n) is not int or n<1 for n in domains):raise ValueError('Positive finite domains required')
        for count in counts:
            if len(count.contributions)!=len(domains) or not 0<=count.minimum<=count.maximum:raise ValueError('Invalid count constraint')
            if any(len(t)!=n or any(type(v) is not int or v<0 for v in t) for t,n in zip(count.contributions,domains)):raise ValueError('Nonnegative integer contribution per local state required')
            previous=len(self.domains);self.domains.append(count.maximum+1)
            start=np.full(count.maximum+1,-np.inf);start[0]=0.;self.factors.append(Factor((previous,),start))
            for g,values in enumerate(count.contributions):
                current=len(self.domains);self.domains.append(count.maximum+1)
                scope=tuple(sorted((g,previous,current)));table=np.full(tuple(self.domains[v] for v in scope),-np.inf)
                for before in range(count.maximum+1):
                    for s,value in enumerate(values):
                        if before+value<=count.maximum:
                            mapping={g:s,previous:before,current:before+value}
                            table[tuple(mapping[v] for v in scope)]=0.
                self.factors.append(Factor(scope,table));previous=current
            end=np.full(count.maximum+1,-np.inf);end[count.minimum:]=0.;self.factors.append(Factor((previous,),end))
        self.domains=tuple(self.domains);self.factors=tuple(self.factors)
        self._check(self.factors)
        # Constraint factors are indicators in log space. Nonzero finite scores
        # are supplied separately to maximize(), never used as counting weights.
        if any(np.any(f.table[np.isfinite(f.table)]!=0) for f in self.factors):raise ValueError('Constraint factors must contain zero or -infinity')

    def _check(self,factors):
        for f in factors:
            if any(v<0 or v>=len(self.domains) for v in f.scope) or f.table.shape!=tuple(self.domains[v] for v in f.scope):raise ValueError('Factor dimensions mismatch')

    def _order(self,factors):
        graph={v:set() for v in range(len(self.domains))}
        for f in factors:
            for a,b in combinations(f.scope,2):graph[a].add(b);graph[b].add(a)
        order=[];max_width=0;max_cells=1
        while graph:
            def key(v):
                ns=sorted(graph[v]);fill=sum(b not in graph[a] for a,b in combinations(ns,2))
                return fill,math.prod(self.domains[x] for x in [v]+ns),v
            v=min(graph,key=key);neighbors=sorted(graph[v]);width=len(neighbors)
            cells=math.prod(self.domains[x] for x in [v]+neighbors)
            if width>self.max_width or cells>self.max_entries:raise UnsupportedGraph(width,cells)
            max_width=max(max_width,width);max_cells=max(max_cells,cells);order.append(v)
            for a,b in combinations(neighbors,2):graph[a].add(b);graph[b].add(a)
            for a in neighbors:graph[a].remove(v)
            del graph[v]
        return order,{'induced_width':max_width,'max_clique_entries':max_cells,'variables':len(self.domains)}

    def _eliminate(self,scores=(),fixed=None,count=False):
        fixed=fixed or {};self._check(scores)
        for v,s in fixed.items():
            if not 0<=v<len(self.domains) or not 0<=s<self.domains[v]:raise ValueError('Invalid evidence')
        factors=list(self.factors)+list(scores)
        for v,s in fixed.items():
            a=np.full(self.domains[v],-np.inf);a[s]=0.;factors.append(Factor((v,),a))
        order,stats=self._order(factors);tables=[]
        for f in factors:
            tables.append((f.scope,np.isfinite(f.table).astype(object) if count else f.table))
        records=[]
        for v in order:
            selected=[f for f in tables if v in f[0]];tables=[f for f in tables if v not in f[0]]
            union=tuple(sorted({v}|{w for scope,_ in selected for w in scope}))
            shape=tuple(self.domains[w] for w in union)
            joined=np.ones(shape,dtype=object) if count else np.zeros(shape)
            for scope,table in selected:
                aligned=_aligned(table,scope,union,self.domains)
                if count:joined*=aligned
                else:joined+=aligned
            axis=union.index(v);remaining=tuple(w for w in union if w!=v)
            if count:reduced=joined.sum(axis=axis)
            else:
                records.append((v,remaining,np.argmax(joined,axis=axis)))
                reduced=np.max(joined,axis=axis)
            tables.append((remaining,reduced))
        if count:
            value=1
            for _,t in tables:value*=int(t)
            return value,None,stats
        value=sum(float(t) for _,t in tables)
        if not np.isfinite(value):return value,None,stats
        state={}
        for v,scope,arg in reversed(records):state[v]=int(arg[tuple(state[w] for w in scope)])
        return value,tuple(state[v] for v in range(len(self.base_domains))),stats

    def validate(self,state):
        if len(state)!=len(self.base_domains) or any(not isinstance(s,(int,np.integer)) or not 0<=s<n for s,n in zip(state,self.base_domains)):return False
        return all(np.isfinite(f.table[tuple(state[v] for v in f.scope)]) for f in self.base_factors) and all(c.minimum<=sum(t[s] for t,s in zip(c.contributions,state))<=c.maximum for c in self.counts)

    def count(self):return self._eliminate(count=True)[0]

    def maximize(self,scores=()):return self._eliminate(scores=scores)

    def sample(self,seed):
        rng=random.Random(int(seed));fixed={}
        for v,n in enumerate(self.base_domains):
            counts=[self._eliminate(fixed={**fixed,v:s},count=True)[0] for s in range(n)]
            total=sum(counts)
            if not total:raise ValueError('No admissible organization')
            draw=rng.randrange(total)
            for s,value in enumerate(counts):
                if draw<value:fixed[v]=s;break
                draw-=value
        return tuple(fixed[v] for v in range(len(self.base_domains)))

    def enumerate(self,limit=2_000_000):
        if math.prod(self.base_domains)>limit:raise ValueError('Explicit enumeration limit exceeded')
        return tuple(s for s in product(*(range(n) for n in self.base_domains)) if self.validate(s))


class ExplicitCatalogue:
    def __init__(self,domains,states):
        self.base_domains=tuple(domains);self.states=tuple(sorted(set(tuple(s) for s in states)))
        if not self.states or any(len(s)!=len(domains) or any(not isinstance(v,(int,np.integer)) or not 0<=v<n for v,n in zip(s,domains)) for s in self.states):raise ValueError('Nonempty valid explicit catalogue required')
    def validate(self,state):return tuple(state) in self.states
    def count(self):return len(self.states)
    def enumerate(self,limit=2_000_000):
        if len(self.states)>limit:raise ValueError('Explicit enumeration limit exceeded')
        return self.states
    def sample(self,seed):return random.Random(int(seed)).choice(self.states)
    def maximize(self,scores=()):
        def value(state):return sum(float(f.table[tuple(state[v] for v in f.scope)]) for f in scores)
        result=max(self.states,key=value)
        return value(result),result,{'enumerated':len(self.states)}

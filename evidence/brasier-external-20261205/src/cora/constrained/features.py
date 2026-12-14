"""Reference-coded block states on arbitrary admissible slices."""
from dataclasses import dataclass
from itertools import combinations
import numpy as np


@dataclass(frozen=True)
class BlockFeatures:
    domains: tuple[int, ...]
    pairs: tuple[tuple[int, int], ...] = ()

    def __post_init__(self):
        if not self.domains or any(type(n) is not int or n<1 for n in self.domains):raise ValueError('Positive block domains required')
        pairs=tuple(sorted(tuple(sorted(p)) for p in self.pairs))
        if len(set(pairs))!=len(pairs) or any(len(p)!=2 or p[0]==p[1] or min(p)<0 or max(p)>=len(self.domains) for p in pairs):raise ValueError('Invalid interaction pairs')
        object.__setattr__(self,'pairs',pairs)

    @property
    def terms(self):
        terms=[()]
        terms += [((g,s),) for g,n in enumerate(self.domains) for s in range(1,n)]
        terms += [((g,s),(h,t)) for g,h in self.pairs for s in range(1,self.domains[g]) for t in range(1,self.domains[h])]
        return tuple(terms)

    @property
    def dimension(self):return len(self.terms)

    def row(self,state):
        if len(state)!=len(self.domains) or any(not isinstance(s,(int,np.integer)) or not 0<=s<n for s,n in zip(state,self.domains)):raise ValueError('Unknown local organization state')
        return np.array([all(state[g]==s for g,s in term) for term in self.terms],float)

    def matrix(self,states):return np.stack([self.row(s) for s in states])

    def factors(self,theta):
        from .constraints import Factor
        theta=np.asarray(theta,float)
        if theta.shape!=(self.dimension,) or not np.isfinite(theta).all():raise ValueError('Finite coefficient vector required')
        tables={():np.array(theta[0])}
        for term,value in zip(self.terms[1:],theta[1:]):
            scope=tuple(g for g,s in term)
            if scope not in tables:tables[scope]=np.zeros(tuple(self.domains[g] for g in scope))
            tables[scope][tuple(s for g,s in term)]+=value
        return tuple(Factor(k,v) for k,v in tables.items())

    def metadata(self):
        return {'construction':'reference_coded_nonrectangular_blocks','domains':list(self.domains),
                'pairs':[list(p) for p in self.pairs],'dimension':self.dimension,
                'causal_factorization_certified':False,'coefficient_uniqueness_asserted':False}

    def extensions(self):return [p for p in combinations(range(len(self.domains)),2) if p not in self.pairs]

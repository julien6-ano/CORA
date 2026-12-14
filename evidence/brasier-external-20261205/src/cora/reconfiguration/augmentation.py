"""Outcome-free experiment augmentation on an explicitly admissible catalogue.

The exact reference enumerates a FINITE integer allocation grid and solves LPs
for simultaneous coordinate-box radii. It does not optimize the existing conic
radius or claim a new general experimental-design theorem. All certificates are
numerical, conditional on public features, residual and noise bounds.
"""
from dataclasses import dataclass
from heapq import heappop, heappush
import math
import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class AugmentationProblem:
    features: object
    available: tuple[int, ...]
    targets: tuple[int, ...]
    initial_counts: object
    experiment_costs: object
    noise_proxies: object
    precision: float
    structural_bound: float = 0.
    delta: float = .05
    baseline: int = 0

    def __post_init__(self):
        x=np.array(self.features,float,copy=True)
        if x.ndim!=2 or not len(x) or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError('Finite public feature matrix required')
        k=len(x)
        for name in ('available','targets'):
            v=tuple(getattr(self,name))
            if not v or len(set(v))!=len(v) or any(type(i) is not int or not 0<=i<k for i in v):
                raise ValueError('Unique admissible indices required: '+name)
            object.__setattr__(self,name,tuple(sorted(v)))
        if type(self.baseline) is not int or self.baseline not in self.targets:
            raise ValueError('Status quo must be a target')
        n=np.asarray(self.initial_counts)
        if n.shape!=(k,) or n.dtype.kind not in 'iu' or np.any(n<0):raise ValueError('Nonnegative integer counts required')
        n=np.array(n,dtype=np.int64,copy=True)
        for name in ('experiment_costs','noise_proxies'):
            v=np.array(getattr(self,name),float,copy=True)
            if v.shape!=(k,) or not np.isfinite(v).all() or np.any(v<0):raise ValueError('Finite nonnegative '+name+' required')
            if name=='experiment_costs' and np.any(v<=0):raise ValueError('Strictly positive per-query experiment costs required')
            v.flags.writeable=False;object.__setattr__(self,name,v)
        if not np.isfinite(self.precision) or self.precision<0 or not np.isfinite(self.structural_bound) or self.structural_bound<0 or not 0<self.delta<1:
            raise ValueError('Nonnegative precision/residual bound and valid delta required')
        x.flags.writeable=False;n.flags.writeable=False
        object.__setattr__(self,'features',x);object.__setattr__(self,'initial_counts',n)


def _lp(problem, experiments, widths):
    """Minimize h^T|a| + eta|P_E a-b| for every requested contrast."""
    x=problem.features;e=np.asarray(experiments,int);k=len(x);m=len(e)
    embed=np.eye(k)[:,e]
    rows=[]
    for t in problem.targets:
        if t==problem.baseline:
            rows.append({'target':t,'identifiable':True,'radius':0.,'weights':[0.]*m,'bias_amplification':0.,'statistical_radius':0.});continue
        b=np.eye(k)[t]-np.eye(k)[problem.baseline];d=x[t]-x[problem.baseline]
        # a unrestricted; u >= |a|; v >= |P_E a-b|.
        objective=np.r_[np.zeros(m),widths,np.full(k,problem.structural_bound)]
        inequalities=np.block([[np.eye(m),-np.eye(m),np.zeros((m,k))],
                               [-np.eye(m),-np.eye(m),np.zeros((m,k))],
                               [embed,np.zeros((k,m)),-np.eye(k)],
                               [-embed,np.zeros((k,m)),-np.eye(k)]])
        bounds=[(None,None)]*m+[(0,None)]*(m+k)
        result=linprog(objective,A_ub=inequalities,b_ub=np.r_[np.zeros(2*m),b,-b],
                       A_eq=np.column_stack((x[e].T,np.zeros((x.shape[1],m+k)))),b_eq=d,bounds=bounds,method='highs')
        if result.status==2:
            rows.append({'target':t,'identifiable':False,'radius':None,'weights':None});continue
        if not result.success:raise RuntimeError('Precision LP not solved: '+result.message)
        a=result.x[:m];residual=np.linalg.norm(x[e].T@a-d)
        if residual>1e-7:raise RuntimeError('LP equality residual exceeds declared numerical tolerance')
        bias=float(np.abs(embed@a-b).sum());noise=float(np.abs(a)@widths)
        rows.append({'target':t,'identifiable':True,'radius':noise+problem.structural_bound*bias,
                     'weights':a.tolist(),'bias_amplification':bias,'statistical_radius':noise,'equality_residual':float(residual)})
    return rows


def precision(problem, counts=None, *, noiseless=False):
    counts=problem.initial_counts if counts is None else np.asarray(counts)
    if counts.shape!=(len(problem.features),) or counts.dtype.kind not in 'iu' or np.any(counts<0):raise ValueError('Nonnegative integer allocation required')
    e=np.flatnonzero(counts)
    if not len(e):
        rows=[{'target':t,'identifiable':t==problem.baseline,'radius':0. if t==problem.baseline else None,'weights':[]} for t in problem.targets]
    else:
        # Union over public catalogue coordinates, fixed before outcomes; no
        # independence across coordinates is needed for this union bound.
        widths=np.zeros(len(e)) if noiseless else problem.noise_proxies[e]*np.sqrt(2*np.log(2*len(problem.features)/problem.delta)/counts[e])
        rows=_lp(problem,e,widths)
    unsupported=[r['target'] for r in rows if not r['identifiable']]
    worst=None if unsupported else max(r['radius'] for r in rows)
    return {'experiments':e.tolist(),'counts':counts.tolist(),'targets':rows,'unsupported_targets':unsupported,
            'max_radius':worst,'meets_precision':worst is not None and worst<=problem.precision+1e-9,
            'radius_type':'simultaneous_coordinate_box','formal_arithmetic_verified':False,
            'numerical_tolerances':{'precision':1e-9,'lp_equality':1e-7}}


def ambiguity(problem):
    """Uniform noiseless modulus, NOT a conditional interval for arbitrary data.

    Return two class members with identical executable values. The half-modulus
    equals min_a eta||P_E a-b||_1 by classical LP duality when estimable.
    """
    x=problem.features;k,d=x.shape
    e=sorted(set(problem.available)|set(np.flatnonzero(problem.initial_counts).tolist()))
    counts=np.zeros(k,dtype=int);counts[e]=1
    dual=precision(problem,counts,noiseless=True);witnesses=[]
    for row in dual['targets']:
        t=row['target'];b=np.eye(k)[t]-np.eye(k)[problem.baseline]
        if t==problem.baseline:continue
        c=np.r_[x[t]-x[problem.baseline],b]
        # Null direction is unbounded even at eta=0. Give a normalized witness.
        if not row['identifiable']:
            _,_,vt=np.linalg.svd(x[e],full_matrices=True)
            rank=np.linalg.matrix_rank(x[e]);null=vt[rank:].T;v=null@(null.T@(x[t]-x[problem.baseline]));v/=np.linalg.norm(v)
            theta=v;residual=np.zeros(k);unbounded=True
        else:
            fit=linprog(-c,A_eq=np.column_stack((x[e],np.eye(k)[e])),b_eq=np.zeros(len(e)),
                        bounds=[(None,None)]*d+[(-problem.structural_bound,problem.structural_bound)]*k,method='highs')
            if not fit.success:raise RuntimeError('Primal ambiguity LP failed: '+fit.message)
            theta=fit.x[:d];residual=fit.x[d:];unbounded=False
        world=x@theta+residual
        if np.max(np.abs(world[e]),initial=0)>1e-7:raise RuntimeError('Invalid indistinguishability witness')
        radius=None if unbounded else float(b@world)
        if not unbounded and not np.isclose(radius,row['radius'],atol=1e-7,rtol=1e-7):raise RuntimeError('Primal/dual modulus disagreement')
        witnesses.append({'target':t,'unbounded':unbounded,'theta_plus':theta.tolist(),'residual_plus':residual.tolist(),
                          'world_plus':world.tolist(),'world_minus':(-world).tolist(),
                          'half_modulus':radius,'diameter':None if unbounded else 2*radius,
                          'experimental_disagreement':float(np.max(np.abs(world[e])*2,initial=0))})
    return {**dual,'witnesses':witnesses,'scope':'uniform modulus over declared linear-plus-residual class, not data-conditioned posterior uncertainty',
            'impossible_at_any_replication':bool(dual['unsupported_targets'] or dual['max_radius']>problem.precision+1e-9)}


def augment(problem, *, max_added_queries=16, max_configurations=10000, strategy='exhaustive'):
    """Minimum additional cost on a finite grid, or a labelled greedy incumbent.

    Exactness concerns exhaustive integer allocations with this LP radius and
    query ceiling, subject to numerical tolerances. Reaching the search limit
    never becomes an optimality or infeasibility certificate.
    """
    if type(max_added_queries) is not int or max_added_queries<0 or type(max_configurations) is not int or max_configurations<1:raise ValueError('Finite nonnegative query ceiling and positive search limit required')
    if strategy not in ('exhaustive','greedy'):raise ValueError('Unknown augmentation strategy')
    floor=ambiguity(problem)
    result={'strategy':strategy,'max_added_queries':max_added_queries,'max_configurations':max_configurations,
            'ambiguity':floor,'optimality_scope':'finite integer allocation grid and coordinate-box radius; numerical LP',
            'formal_arithmetic_verified':False,'requested_precision':problem.precision,'structural_bound':problem.structural_bound,
            'numerical_tolerances':{'precision':1e-9,'lp_equality':1e-7}}
    if floor['impossible_at_any_replication']:
        return {**result,'status':'impossible_available_pool','configurations_evaluated':0,'allocation':None,'additional_cost':None,'optimality_claimed':False}
    start=tuple(int(n) for n in problem.initial_counts);base=np.array(start)
    queue=[(0.,start)];seen={start};cache={};evaluated=0;limited=False;best_effort=None
    def score(counts,cost):
        nonlocal evaluated,limited,best_effort
        if counts not in cache:
            if evaluated>=max_configurations:limited=True;return None
            cache[counts]=precision(problem,np.array(counts));evaluated+=1
        value=cache[counts]
        quality=(len(value['unsupported_targets']),math.inf if value['max_radius'] is None else value['max_radius'],cost)
        if best_effort is None or quality<best_effort[0]:best_effort=(quality,counts,value)
        return value
    def found(cost,counts,value):
        return {**result,'status':'optimal_on_finite_grid' if strategy=='exhaustive' else 'feasible_heuristic',
                'configurations_evaluated':evaluated,'allocation':list(counts),'additional_cost':cost,'precision':value,
                'optimality_claimed':strategy=='exhaustive'}
    while queue:
        cost,counts=heappop(queue);allocation=np.array(counts);value=score(counts,cost)
        if value is None:break
        if value['meets_precision']:return found(cost,counts,value)
        if allocation.sum()-base.sum()>=max_added_queries:continue
        candidates=[]
        for i in problem.available:
            new=allocation.copy();new[i]+=1;key=tuple(new.tolist())
            if key in seen:continue
            seen.add(key);newcost=float((new-base)@problem.experiment_costs)
            if strategy=='exhaustive':heappush(queue,(newcost,key))
            else:
                candidate=score(key,newcost)
                if candidate is None:break
                rank=int(np.linalg.matrix_rank(problem.features[np.flatnonzero(new)]))
                radius=math.inf if candidate['max_radius'] is None else candidate['max_radius']
                old_radius=value['max_radius']
                improvement=0. if old_radius is None else (old_radius-radius)/problem.experiment_costs[i]
                priority=(not candidate['meets_precision'],newcost if candidate['meets_precision'] else len(candidate['unsupported_targets']),
                          0 if candidate['meets_precision'] else -rank,0. if candidate['meets_precision'] else -improvement,radius,i)
                candidates.append((priority,newcost,key,candidate))
        if strategy=='greedy' and candidates:
            _,newcost,key,candidate=min(candidates)
            if candidate['meets_precision']:return found(newcost,key,candidate)
            heappush(queue,(newcost,key))
        if limited:break
    return {**result,'status':'unresolved_search_limit' if limited else ('infeasible_finite_grid' if strategy=='exhaustive' else 'heuristic_query_limit'),
            'configurations_evaluated':evaluated,'allocation':None,'additional_cost':None,'optimality_claimed':False,
            'best_effort_allocation':list(best_effort[1]) if best_effort else None,
            'best_effort_precision':best_effort[2] if best_effort else None}

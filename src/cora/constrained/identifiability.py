"""Classical estimability specialized to admissible organization values.

All certificates are numerical algebraic statements conditional on the model,
not assertions about correctness of a supplied causal factorization.
"""
import numpy as np


def decomposition(x,tolerance=1e-9):
    x=np.asarray(x,float)
    if x.ndim!=2 or not np.isfinite(x).all():raise ValueError('Finite design required')
    _,s,vt=np.linalg.svd(x,full_matrices=x.shape[0]<x.shape[1])
    rank=int(np.sum(s>tolerance*max(1.,s[0] if len(s) else 0.)))
    basis=vt[:rank].T;null=vt[rank:].T
    return rank,basis@basis.T,null


def diagnose(features,experiments,baseline=0,tolerance=1e-8):
    f=np.asarray(features,float);e=np.asarray(experiments,int)
    if f.ndim!=2 or not np.isfinite(f).all() or e.ndim!=1 or not len(e) or len(set(e))!=len(e) or np.any(e<0) or np.any(e>=len(f)) or not 0<=baseline<len(f):raise ValueError('Invalid public design')
    rank,projector,null=decomposition(f[e]);d=f-f[baseline]
    vr=f-f@projector;dr=d-d@projector
    identified=np.linalg.norm(dr,axis=1)<=tolerance
    witnesses={}
    for i in np.flatnonzero(~identified):
        v=dr[i]/np.linalg.norm(dr[i]);witnesses[int(i)]={'direction':v.tolist(),
            'max_experiment_residual':float(np.max(np.abs(f[e]@v),initial=0.)),
            'contrast_change':float(d[i]@v)}
    return {'rank':rank,'parameters':f.shape[1],'coefficient_identifiable':rank==f.shape[1],
            'value_identifiable':(np.linalg.norm(vr,axis=1)<=tolerance).tolist(),
            'contrast_identifiable':identified.tolist(),'witnesses':witnesses,
            'scope':'algebraic conditional on declared features','tolerance':tolerance}


def bipartite_diagnostics(domains,states,experiments,baseline=0):
    if len(domains)!=2:raise ValueError('Two blocks required')
    n=sum(domains);parent=list(range(n))
    def find(v):
        while parent[v]!=v:parent[v]=parent[parent[v]];v=parent[v]
        return v
    for i in experiments:
        u,v=states[i];a,b=find(u),find(domains[0]+v)
        if a!=b:parent[max(a,b)]=min(a,b)
    roots=sorted({find(v) for v in range(n)});component={r:i for i,r in enumerate(roots)}
    def charge(state):
        row=np.zeros(len(roots),int);row[component[find(state[0])]]+=1;row[component[find(domains[0]+state[1])]]-=1
        return row
    charges=np.array([charge(s) for s in states])
    return {'components':[component[find(v)] for v in range(n)],'component_count':len(roots),
            'incidence_rank':n-len(roots),'value_identifiable':np.all(charges==0,axis=1).tolist(),
            'contrast_identifiable':np.all(charges==charges[baseline],axis=1).tolist()}


def equivalent_models(a,b,tolerance=1e-8):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.ndim!=2 or b.ndim!=2 or len(a)!=len(b):raise ValueError('Same admissible rows required')
    ra=np.linalg.matrix_rank(a,tol=tolerance);rb=np.linalg.matrix_rank(b,tol=tolerance)
    both=np.linalg.matrix_rank(np.column_stack((a,b)),tol=tolerance)
    return {'equivalent_on_catalogue':bool(ra==rb==both),'first_rank':int(ra),'second_rank':int(rb),'combined_rank':int(both)}


def implicit_basis(experiments,targets,features,baseline,tolerance=1e-8):
    if experiments.base_domains!=features.domains or targets.base_domains!=features.domains:raise ValueError('Block domains differ')
    if not targets.validate(baseline):raise ValueError('Baseline target is invalid')
    rows=[];states=[];calls=0;stats=[]
    # Each accepted witness increases rank. Never enumerate a Cartesian catalogue.
    while True:
        x=np.array(rows).reshape((-1,features.dimension));rank,_,null=decomposition(x)
        best=None
        for v in null.T:
            for sign in (1.,-1.):
                value,state,info=experiments.maximize(features.factors(sign*v));calls+=1;stats.append(info)
                if state is not None and abs(value)>tolerance and (best is None or abs(value)>best[0]):best=(abs(value),state)
        if best is None:break
        new=features.row(best[1]);new_rank=decomposition(np.vstack((x,new)))[0]
        if new_rank<=rank:raise RuntimeError('Optimizer witness failed rank increase')
        rows.append(new);states.append(best[1])
        if new_rank==features.dimension:break
    x=np.array(rows).reshape((-1,features.dimension));rank,_,null=decomposition(x)
    witnesses=[];ref=features.row(baseline)
    for v in null.T:
        for sign in (1.,-1.):
            value,state,info=targets.maximize(features.factors(sign*v));calls+=1;stats.append(info)
            if state is not None:
                gap=value-sign*float(ref@v)
                if abs(gap)>tolerance:
                    witnesses.append({'target':list(state),'direction':v.tolist(),'contrast_change':float((features.row(state)-ref)@v)})
    return {'basis_states':[list(s) for s in states],'rank':rank,'dimension':features.dimension,
            'all_target_contrasts_identifiable':not witnesses,'witnesses':witnesses,'oracle_calls':calls,
            'max_induced_width':max((s.get('induced_width',0) for s in stats),default=0),
            'max_clique_entries':max((s.get('max_clique_entries',0) for s in stats),default=0),
            'scope':'numerical algebraic coverage conditional on supplied factorization; no causal or statistical certification'}


def replacement_experiments(features,available,observed,targets,costs,baseline=0,tolerance=1e-8):
    """Outcome-free greedy construction of informative admissible probes.

    Weighted residual reduction is a design heuristic, not a minimum-cost
    optimality theorem. Final remaining ambiguity has explicit null witnesses.
    """
    f=np.asarray(features,float);costs=np.asarray(costs,float)
    available=tuple(available);chosen=list(dict.fromkeys(observed));targets=np.asarray(targets,int)
    if costs.shape!=(len(f),) or np.any(costs<0) or not np.isfinite(costs).all():raise ValueError('Known nonnegative costs required')
    if not available or any(i<0 or i>=len(f) for i in (*available,*chosen,*targets)):raise ValueError('Invalid public indices')
    added=[]
    while True:
        x=f[chosen] if chosen else np.empty((0,f.shape[1]));_,projector,_=decomposition(x)
        residual=(f[targets]-f[baseline])@(np.eye(f.shape[1])-projector)
        if np.max(np.linalg.norm(residual,axis=1),initial=0)<=tolerance:break
        candidates=[]
        for i in available:
            if i in chosen:continue
            q=f[i]-f[i]@projector;norm=q@q
            score=float(np.sum((residual@q)**2)/(norm*(1+costs[i]))) if norm>tolerance**2 else 0.
            if score>tolerance**2:candidates.append((score,-i,i))
        if not candidates:break
        i=max(candidates)[2];chosen.append(i);added.append(i)
    if not chosen:
        # A zero-row observation is still executable and makes the generic
        # finite-design diagnostic well-defined; it supplies no information.
        chosen=[available[0]];added=chosen.copy()
    result=diagnose(f,chosen,baseline,tolerance)
    return {'observed':chosen,'added':added,'diagnostics':result,'cost_optimality_claimed':False}

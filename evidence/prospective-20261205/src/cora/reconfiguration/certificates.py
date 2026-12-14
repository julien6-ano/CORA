"""Fixed-design contrast reconstruction with explicit bias amplification.

The guarantees are conditional on a valid value class or an established
uniform residual bound, and a valid JOINT sub-Gaussian covariance proxy.
Estimated marginal variances alone do not satisfy this contract. No oracle
return vector is accepted by the public certificate interface.
"""
import numpy as np


def _design(features,experiments,baseline,covariance):
    x=np.asarray(features,float);e=np.asarray(experiments,int);cov=np.asarray(covariance,float)
    if x.ndim!=2 or not np.isfinite(x).all() or e.ndim!=1 or not len(e) or len(set(e))!=len(e) or np.any(e<0) or np.any(e>=len(x)) or not 0<=baseline<len(x):raise ValueError('Finite public feature matrix and unique executable indices required')
    if cov.shape!=(len(e),len(e)) or not np.isfinite(cov).all() or not np.allclose(cov,cov.T,atol=1e-10):raise ValueError('Symmetric joint noise proxy required')
    if np.linalg.eigvalsh(cov).min()<-1e-9:raise ValueError('Noise proxy must be positive semidefinite')
    return x,e,cov


def reconstruction(features,experiments,covariance_proxy,baseline=0,tolerance=1e-8):
    """Minimum proxy-variance unbiased contrast weights, not a new design theorem.

    The classical equality-constrained quadratic is solved through its KKT
    equations. The same solution computes all target reconstructions. Null
    residuals distinguish non-estimable directions without a ridge prior.
    """
    x,e,cov=_design(features,experiments,baseline,covariance_proxy);a=x[e];d=x-x[baseline]
    block=np.block([[cov,a],[a.T,np.zeros((x.shape[1],x.shape[1]))]])
    rhs=np.vstack((np.zeros((len(e),len(x))),d.T))
    solution=np.linalg.lstsq(block,rhs,rcond=1e-12)[0];weights=solution[:len(e)].T
    residual=weights@a-d;identified=np.linalg.norm(residual,axis=1)<=tolerance
    # P_E a - (e_t-e_0) accounts for overlaps rather than using a loose +2.
    mismatch=np.zeros((len(x),len(x)));mismatch[:,e]=weights
    mismatch[np.arange(len(x)),np.arange(len(x))]-=1.;mismatch[:,baseline]+=1.
    weights[baseline]=0.;mismatch[baseline]=0.;identified[baseline]=True
    variance=np.maximum(0.,np.einsum('ij,jk,ik->i',weights,cov,weights))
    return {'weights':weights,'identifiable':identified,'variance_proxy':variance,
            'bias_amplification':np.abs(mismatch).sum(axis=1),'residual_weights':mismatch,
            'estimability_residual':np.linalg.norm(residual,axis=1),
            'scope':'classical fixed-design reconstruction; numerical linear algebra with declared tolerance'}


def certify(features,experiments,means,covariance_proxy,costs,baseline=0,targets=None,
            structural_bound=0.,delta=.05,*,design_fixed_before_outcomes=False,
            assumptions_established=False,reconstruction_strategy="variance"):
    if not design_fixed_before_outcomes:raise ValueError('Adaptive designs need a separate valid concentration argument')
    if not 0<delta<1 or not np.isfinite(structural_bound) or structural_bound<0:raise ValueError('Known nonnegative structural bound and valid delta required')
    x,e,cov=_design(features,experiments,baseline,covariance_proxy)
    y=np.asarray(means,float);costs=np.asarray(costs,float)
    targets=np.arange(len(x)) if targets is None else np.asarray(targets,int)
    if y.shape!=(len(e),) or not np.isfinite(y).all() or costs.shape!=(len(x),) or np.isnan(costs).any() or np.any(costs<0) or costs[baseline]!=0:raise ValueError('Finite means and known nonnegative plan costs with zero baseline required')
    if targets.ndim!=1 or not len(targets) or len(set(targets))!=len(targets) or np.any(targets<0) or np.any(targets>=len(x)) or baseline not in targets:raise ValueError('Unique reachable targets including status quo required')
    if not np.isfinite(costs[targets]).all():raise ValueError('Every decision target must have a feasible finite-cost plan')
    if reconstruction_strategy not in ('variance','bias_aware'):raise ValueError('Unknown reconstruction strategy')
    rec=(reconstruction(x,e,cov,baseline) if reconstruction_strategy=='variance' else
         bias_aware_reconstruction(x,e,cov,baseline,structural_bound,delta,targets))
    m=max(1,sum(t!=baseline for t in targets));scale=np.sqrt(2*np.log(2*m/delta))
    center=rec['weights']@y-costs
    radii=scale*np.sqrt(rec['variance_proxy'])+structural_bound*rec['bias_amplification']
    lower=center-radii;upper=center+radii;lower[baseline]=upper[baseline]=center[baseline]=0.
    eligible=[int(t) for t in targets if rec['identifiable'][t]]
    best=max(lower[t] for t in eligible)
    selected=baseline if lower[baseline]>=best-1e-12 else min(t for t in eligible if lower[t]>=best-1e-12)
    unsupported=[int(t) for t in targets if not rec['identifiable'][t]]
    regret=None if unsupported else max(0.,float(max(upper[targets])-lower[selected]))
    # Return None for unobservable intervals, never finite ridge extrapolations.
    return {'selected_index':selected,'adopted':selected!=baseline,'regret_upper_bound':regret,
        'conditional_certificate':bool(assumptions_established),'delta':delta,'fixed_design':True,
        'adoption_authorized':bool(assumptions_established and selected!=baseline),
        'formal_arithmetic_verified':False,'numerical_estimability_residual':rec['estimability_residual'],
        'unsupported_targets':unsupported,'target_count':len(targets),'covered_target_count':len(eligible),
        'weights':rec['weights'],'bias_amplification':rec['bias_amplification'],
        'variance_proxy':rec['variance_proxy'],'reconstruction_strategy':reconstruction_strategy,
        'optimization':rec.get('optimization',[]),
        'intervals':[{'target':int(t),'identifiable':bool(rec['identifiable'][t]),
                      'center':float(center[t]) if rec['identifiable'][t] else None,
                      'radius':float(radii[t]) if rec['identifiable'][t] else None,
                      'lower':float(lower[t]) if rec['identifiable'][t] else None,
                      'upper':float(upper[t]) if rec['identifiable'][t] else None} for t in targets],
        'assumptions':['valid terminal-entity quotient and plan costs','uniform structural bound established independently of evaluation truth',
                       'known joint sub-Gaussian proxy for fixed-design means','no oracle values in selector interface'],
        'source_of_tools':'linear estimability, equality-constrained quadratic optimization, triangle inequality, union-bound concentration'}


def bias_aware_reconstruction(features,experiments,covariance_proxy,baseline=0,structural_bound=0.,delta=.05,targets=None):
    """Outcome-free convex radius minimization on a small explicit catalogue.

    A feasible numerical solution always supplies a valid conditional radius;
    solver convergence does not establish exact optimality. Retaining the
    minimum-variance start when numerical optimization fails makes the returned
    bound no worse than that baseline. Public solver limits are explicit.
    """
    from scipy.linalg import qr
    from scipy.optimize import minimize,LinearConstraint,Bounds
    x,e,cov=_design(features,experiments,baseline,covariance_proxy)
    if len(e)>64 or len(x)>256:raise ValueError('Bias-aware explicit solver supports <=64 probes and <=256 organizations')
    if not np.isfinite(structural_bound) or structural_bound<0 or not 0<delta<1:raise ValueError('Nonnegative known structural bound and valid delta required')
    targets=np.arange(len(x)) if targets is None else np.asarray(targets,int)
    if targets.ndim!=1 or not len(targets) or baseline not in targets or len(set(targets))!=len(targets) or np.any(targets<0) or np.any(targets>=len(x)):raise ValueError('Unique target indices including status quo required')
    result=reconstruction(x,e,cov,baseline);events=[];k=np.sqrt(2*np.log(2*max(1,len(targets)-1)/delta))
    _,r,pivots=qr(x[e],mode='economic',pivoting=True)
    rank=np.linalg.matrix_rank(x[e]);coords=pivots[:rank];xe=x[e].T[coords]
    for target in targets:
        if target==baseline or not result['identifiable'][target]:continue
        entities=sorted(set(e.tolist())|{int(target),baseline});p=len(entities);n=len(e)
        c=np.zeros((p,n));b=np.zeros(p)
        for j,index in enumerate(e):c[entities.index(int(index)),j]=1.
        b[entities.index(int(target))]+=1.;b[entities.index(baseline)]-=1.
        def radius(a):return k*np.sqrt(max(0.,a@cov@a))+structural_bound*np.abs(c@a-b).sum()
        original=result['weights'][target].copy();initial=original.copy()
        if target in e and baseline in e:
            direct=np.zeros(n);direct[np.flatnonzero(e==target)[0]]=1.;direct[np.flatnonzero(e==baseline)[0]]-=1.
            if radius(direct)<radius(initial):initial=direct
        std=np.sqrt(max(0.,initial@cov@initial))
        start=np.r_[initial,np.abs(c@initial-b),std]
        eq=np.hstack((xe,np.zeros((rank,p+1))));d=(x[target]-x[baseline])[coords]
        plus=np.hstack((-c,np.eye(p),np.zeros((p,1))))
        minus=np.hstack((c,np.eye(p),np.zeros((p,1))))
        objective=np.r_[np.zeros(n),np.full(p,structural_bound),k]
        def cone(v):return v[-1]-np.sqrt(max(0.,v[:n]@cov@v[:n]))
        def jac(v):
            scale=np.sqrt(max(0.,v[:n]@cov@v[:n]));g=np.zeros_like(v);g[-1]=1.
            if scale>1e-15:g[:n]=-(cov@v[:n])/scale
            return g
        fit=minimize(lambda v:float(objective@v),start,jac=lambda v:objective,method='SLSQP',
            bounds=Bounds(np.r_[np.full(n,-np.inf),np.zeros(p+1)],np.full(n+p+1,np.inf)),
            constraints=[LinearConstraint(eq,d,d),LinearConstraint(plus,-b,np.inf),LinearConstraint(minus,b,np.inf),
                         {'type':'ineq','fun':cone,'jac':jac}],options={'ftol':1e-10,'maxiter':200})
        candidate=fit.x[:n];feasible=np.max(np.abs(candidate@x[e]-(x[target]-x[baseline])))<=1e-7
        if not feasible or radius(initial)<radius(candidate):candidate=initial;feasible=True
        old=radius(original);new=radius(candidate);accepted=bool(new<old-1e-10)
        if accepted:
            result['weights'][target]=candidate
            mismatch=np.zeros(len(x));mismatch[e]=candidate;mismatch[target]-=1.;mismatch[baseline]+=1.
            result['residual_weights'][target]=mismatch
            result['bias_amplification'][target]=np.abs(mismatch).sum()
            result['variance_proxy'][target]=max(0.,candidate@cov@candidate)
            result['estimability_residual'][target]=np.linalg.norm(candidate@x[e]-(x[target]-x[baseline]))
        events.append({'target':int(target),'converged':bool(fit.success),'message':str(fit.message),'accepted_feasible_improvement':accepted,
            'radius_before':float(old),'radius_after':float(min(old,new))})
    result['optimization']=events;result['optimality_certified']=False
    return result

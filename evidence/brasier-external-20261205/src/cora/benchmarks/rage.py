"""Oracle-free bridge to the authors' RAGE design and rounding implementation.

Fixed-budget truncation is an explicit adaptation of fixed-confidence RAGE.
No fixed-confidence identification claim is attached to a truncated phase.
"""
from functools import lru_cache
import time
import numpy as np
from cora.vendor.rage_upstream import RAGE


def experimental_coordinates(features,experiments,targets):
    x=np.asarray(features,float);_,s,vt=np.linalg.svd(x[experiments],full_matrices=False)
    rank=int(np.sum(s>max(x[experiments].shape)*np.finfo(float).eps*s[0]));basis=vt[:rank].T
    z=x[targets];residual=z-z@basis@basis.T
    if np.max(np.linalg.norm(residual,axis=1),initial=0)>1e-7:
        raise ValueError('RAGE decision values not identifiable from the experimental feature span')
    return x@basis


@lru_cache(maxsize=512)
def _allocation(xshape,xbytes,zshape,zbytes):
    x=np.frombuffer(xbytes,np.float64).reshape(xshape);z=np.frombuffer(zbytes,np.float64).reshape(zshape)
    bridge=RAGE.__new__(RAGE)  # Never call the oracle-taking constructor.
    bridge.X=x;bridge.Z=z;bridge.K=len(x);bridge.K_Z=len(z);bridge.d=x.shape[1];bridge.seed=0
    bridge.active_arms=list(range(len(z)));bridge.build_Y()
    weights,rho=bridge.optimal_allocation()
    return weights,rho


def allocation(x,z):
    x=np.ascontiguousarray(x,dtype=np.float64);z=np.ascontiguousarray(z,dtype=np.float64)
    weights,rho=_allocation(x.shape,x.tobytes(),z.shape,z.tobytes())
    return weights.copy(),float(rho)


def rounding(weights,total):
    if total<1:raise ValueError('Positive integer allocation budget required')
    bridge=RAGE.__new__(RAGE)
    result=bridge.rounding(weights,int(total))
    if result.sum()!=total or np.any(result<0):raise RuntimeError('Invalid upstream rounded allocation')
    return result


def phase_elimination(z,active,x,y,costs,sigma,delta):
    # Paper-consistent target count, rather than upstream var-mode's |X|.
    inverse=np.linalg.pinv(x.T@x);theta=inverse@x.T@y
    projector=np.linalg.pinv(x)@x
    scores=z@theta-costs
    kept=[];dropped=[]
    for index in active:
        eliminated=False
        for other in active:
            if other==index:continue
            contrast=z[other]-z[index]
            if np.linalg.norm(contrast-contrast@projector)>1e-7:continue
            radius=sigma*np.sqrt(max(0,float(contrast@inverse@contrast))*2*np.log(2*len(z)**2/delta))
            if scores[other]-scores[index]>radius+1e-10:eliminated=True;break
        (dropped if eliminated else kept).append(int(index))
    if not kept:raise RuntimeError('RAGE eliminated every candidate')
    return np.asarray(kept,int),theta,dropped


def run_rage(public,observe,budgets,seed,config):
    from cora.benchmarks.problems import encode
    from cora.benchmarks.methods import ridge_fit
    experiments,allowed=public.pools(config)
    sigma=float(config.get('validation_noise_proxy',public.noise_scale))
    if not np.isfinite(sigma) or sigma<0:raise ValueError('Known finite nonnegative noise proxy required')
    delta=float(config.get('rage_delta',.05));factor=float(config.get('rage_rounding_factor',10.))
    if not 0<delta<1 or factor<1:raise ValueError('Invalid RAGE confidence/rounding settings')
    features=public.features
    coordinates=experimental_coordinates(features,experiments,allowed)
    relevant=np.unique(np.r_[experiments,allowed])
    cost_representable=np.allclose(coordinates[relevant]@np.linalg.lstsq(coordinates[relevant],public.costs[relevant],rcond=None)[0],public.costs[relevant],atol=1e-8)
    if not cost_representable and not config.get('rage_known_cost_offsets',False):
        raise ValueError('Known costs must be representable for the current RAGE bridge')
    # Explicit prospective extension only. OLS estimates gross value and known
    # offsets enter scores/elimination deterministically. The allocation remains
    # on gross-value contrasts; no published optimality guarantee is inherited.
    stream=0;logs=[];decisions=[]
    for budget in budgets:
        if budget<1:raise ValueError('Positive query cap required')
        start=time.perf_counter();active=allowed.copy();indices=[];outcomes=[];phases=[];phase=1
        latest=None;truncated=False
        while len(indices)<budget and len(active)>1:
            weights,rho=allocation(coordinates[experiments],coordinates[active])
            support=int(np.sum(weights>0));delta_phase=delta/phase**2
            planned=max(int(np.ceil(8*4**(phase-1)*rho*(1+1/factor)*sigma**2*np.log(2*len(allowed)**2/delta_phase))),int(np.ceil(2*factor*support)))
            actual=min(planned,budget-len(indices));counts=rounding(weights,actual)
            phase_indices=[];phase_outcomes=[]
            for index,repetitions in zip(experiments,counts):
                for _ in range(int(repetitions)):
                    outcome=float(observe(int(index),stream));stream+=1
                    if not np.isfinite(outcome):raise ValueError('Nonfinite RAGE feedback')
                    indices.append(int(index));outcomes.append(outcome);phase_indices.append(int(index));phase_outcomes.append(outcome)
                    logs.append({'step':len(indices),'checkpoint':budget,'index':int(index),'outcome':outcome,'phase':phase,
                                 'intervention':public.bits[index].tolist(),'admissible':True,'cost':float(public.costs[index]),'policy_version':public.policy_version})
            px=coordinates[phase_indices];py=np.asarray(phase_outcomes)
            latest=np.linalg.lstsq(px,py,rcond=None)[0];truncated=actual<planned
            previous=active.copy();dropped=[]
            if not truncated:active,latest,dropped=phase_elimination(coordinates,active,px,py,public.costs,sigma,delta_phase)
            phases.append({'phase':phase,'active_before':previous.tolist(),'active_after':active.tolist(),'design_weights':weights.tolist(),
                           'rho_upstream':rho,'planned_queries':planned,'actual_queries':actual,'truncated':truncated,'dropped':dropped,
                           'experimental_dimension':coordinates.shape[1],'phase_rank':int(np.linalg.matrix_rank(px))})
            callback=config.get('trace_callback')
            if callback is not None:
                callback({'kind':'rage_phase_fit','phase':phase,'step':len(indices),
                          'parameters':latest,'predictions':coordinates@latest,
                          'precision_inverse':np.linalg.pinv(px.T@px),
                          'active_before':previous,'active_after':active,
                          'design_weights':weights,'truncated':truncated,
                          'scope':'phase OLS; incomplete phases do not eliminate or inherit stopping guarantees'})
            phase+=1
            if truncated:break
        if latest is None:selected=int(active[0])
        else:selected=int(active[np.argmax((coordinates@latest-public.costs)[active])])
        fit=ridge_fit(features,indices,outcomes,config['ridge'],config['diagnostic_scale']) if indices else None
        decisions.append({'budget':int(budget),'selected_index':selected,'predictions':fit.prediction.tolist() if fit else None,
                          'diagnostic_radius':fit.radius.tolist() if fit else None,'rank':fit.rank if fit else 0,'parameters':fit.parameters if fit else [],
                          'value_identifiable':fit.identifiable.tolist() if fit else [],'queries':len(indices),'certified':False,
                          'experiment_cost':float(public.costs[indices].sum()),'wall_seconds':time.perf_counter()-start,'phases':phases,
                          'known_cost_offset_extension':bool(not cost_representable),'identification_stopped':len(active)==1,'truncated':truncated,'checkpoint_protocol':'standalone capped procedure; no cross-checkpoint reuse',
                          'baseline_source':'author RAGE code 19e51b9; allocation/rounding reused; known-noise/cost bridge; explicit fixed-budget truncation',
                          'certificate_scope':'no published fixed-confidence guarantee under truncation, approximate design, misspecification or unknown noise'})
    return decisions,logs

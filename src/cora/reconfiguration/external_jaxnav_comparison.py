"""Deterministic JaxNav external-baseline comparison; selectors only receive query feedback.

The caller creates a separate guarded callback per method. Evaluation references
must remain outside this module and be consulted only after every decision.
"""
from __future__ import annotations

import numpy as np
from cora.benchmarks.problems import PublicProblem
from cora.benchmarks.rage import run_rage, experimental_coordinates
from cora.reconfiguration.identified_set import identified_intervals
from cora.reconfiguration.box_reconstruction import affine_box_intervals

BUDGET = 12
RAGE_CONFIG = {'validation_noise_proxy': 0.0, 'rage_delta': .05,
               'rage_rounding_factor': 10., 'ridge': .01,
               'diagnostic_scale': 1., 'rage_known_cost_offsets': True}


def guarded_observer(observe, permitted, budget=BUDGET):
    permitted = set(map(int, permitted)); log = []
    def query(index, step):
        if type(index) is not int or index not in permitted:
            raise ValueError('Observation not in accessible catalogue')
        if len(log) >= budget or step != len(log):
            raise ValueError('Observation budget or query order violated')
        value = float(observe(index, step))
        if not np.isfinite(value):
            raise ValueError('Observation must be finite')
        log.append({'index': index, 'step': step, 'value': value})
        return value
    return query, log


def public_problem(plan):
    x=np.asarray(plan['features'],float); n=len(x); base=int(plan['baseline'])
    if base != 0:
        raise ValueError('JaxNav convention requires baseline index zero')
    bits=np.zeros((n,n-1),dtype=int);bits[1:,:]=np.eye(n-1,dtype=int)
    return PublicProblem('jaxnav',bits,np.asarray(plan['costs'],float),np.ones(n,dtype=bool),
       ((),),0.,'jaxnav-deterministic',design=x,
       experiment_indices=tuple(plan['accessible']),decision_indices=tuple(plan['targets']))


def _argmax(scores, targets, baseline):
    best=max(scores[i] for i in targets)
    if scores[baseline]>=best-1e-8:return int(baseline)
    return int(min(i for i in targets if scores[i]>=best-1e-8))


def run_fixed(plan, eta, observe, *, analytic_observed=False):
    """Fixed CORA design: CORA, same-observation OLS, and simple controls.

    The optional shortcut applies only to exact observed contrasts after the
    same feasibility check; the historical LP-only route remains the default.
    """
    x=np.asarray(plan['features'],float); costs=np.asarray(plan['costs'],float)
    targets=list(plan['targets']); baseline=int(plan['baseline'])
    counts=np.asarray(plan['counts'],dtype=int)
    if counts.shape!=(len(x),) or np.any(counts<0) or counts.sum()!=BUDGET or counts[baseline]<1:
        raise ValueError('Invalid fixed acquisition')
    if not set(np.flatnonzero(counts))<=set(plan['accessible']):
        raise ValueError('Fixed acquisition requests inaccessible observation')
    query,log=guarded_observer(observe,plan['accessible'])
    idx=[]; values=[]
    for i,c in enumerate(counts):
        for _ in range(c):idx.append(i);values.append(query(i,len(idx)-1))
    exp=sorted(set(idx));y=np.array([np.mean([v for j,v in zip(idx,values) if j==i]) for i in exp]);r=np.zeros(len(exp))
    projection=identified_intervals(x,exp,y,y,costs,baseline=baseline,targets=targets,structural_bound=float(eta),assumptions_established=False,analytic_observed=analytic_observed)
    affine=affine_box_intervals(x,exp,y,r,costs,float(eta),baseline=baseline,targets=targets)
    b=exp.index(baseline);observed_scores={i:float(y[k]-y[b]-costs[i]) for k,i in enumerate(exp) if i in targets}; observed_scores[baseline]=0.
    best_observed=_argmax(observed_scores,list(observed_scores),baseline)
    points={row['target']:row['center'] for row in affine['intervals'] if row['identifiable']}
    point=_argmax(points,list(points),baseline)
    coords=experimental_coordinates(x,exp,targets)
    theta=np.linalg.lstsq(coords[idx],values,rcond=None)[0];ols=coords@theta-costs
    best=float(np.max(ols[targets]));ols_selected=int(next(i for i in targets if ols[i]>=best-1e-10))
    return {'cora':int(projection['suggested_index']), 'best_observed':best_observed,
       'point_estimate':point,'status_quo':baseline,'same_data_ols':ols_selected,
       'cora_status':projection['status'], 'cora_intervals':projection['intervals'],
       'same_data_ols_rank':int(np.linalg.matrix_rank(coords[idx])),
       'same_data_ols_dimension':int(coords.shape[1]),'queries':log}


def run_capped_rage(plan, observe):
    """RAGE author allocation and rounding, capped first phase; no certificate."""
    public=public_problem(plan);query,log=guarded_observer(observe,plan['accessible'])
    decisions,_=run_rage(public,query,[BUDGET],0,RAGE_CONFIG)
    d=decisions[0]
    return {'selected':d['selected_index'],'queries':log,'phases':d['phases'],
      'truncated':d['truncated'],'known_cost_offset_extension':d['known_cost_offset_extension'],
      'certificate':False,'certificate_scope':d['certificate_scope']}


def run_alieva_single_phase(plan, observe):
    """Single-phase transductive adaptation; not Alieva's published algorithm."""
    from cora.benchmarks.alieva import run_alieva
    public=public_problem(plan);query,log=guarded_observer(observe,plan['accessible'])
    decisions,_=run_alieva(public,query,[BUDGET],0,{'alieva_mode':'single_phase_transductive'})
    d=decisions[0]
    return {'selected':d['selected_index'],'queries':log,'phases':d['phases'],
       'certificate':False,'certificate_scope':d['certificate_scope'],
       'experimental_rank':d['experimental_rank'], 'mode':d['mode']}


def run_complete_budget_100(plan, eta, observe):
    """All 20 accessible targets each measured five times, deterministic JaxNav."""
    x=np.asarray(plan['features'],float);costs=np.asarray(plan['costs'],float)
    targets=list(plan['targets']);baseline=int(plan['baseline'])
    if len(targets)!=20 or set(plan['accessible'])!=set(targets):
        raise ValueError('This comparison requires the complete 20-target experimental pool')
    query,log=guarded_observer(observe,plan['accessible'],budget=100)
    exp=sorted(targets); y=[]
    for i in exp:
        samples=[query(i,len(log)) for _ in range(5)]
        if max(samples)-min(samples)>1e-8:
            raise ValueError('Expected deterministic repeats')
        y.append(float(np.mean(samples)))
    projection=identified_intervals(x,exp,y,y,costs,baseline=baseline,targets=targets,structural_bound=float(eta),assumptions_established=False)
    return {'cora':int(projection['suggested_index']),'cora_status':projection['status'],
            'queries':log,'certificate':False}


def run_complete_published(plan, observe, name, budget=100):
    """Published-method budget accounting on the full-access 20-arm problem."""
    from cora.benchmarks.published_baselines import run_published
    from cora.benchmarks.alieva import run_alieva
    public=public_problem(plan);query,log=guarded_observer(observe,plan['accessible'],budget=budget)
    if name in ('od_linbai','sequential_halving'):
        decisions,_=run_published(name,public,query,[budget],0,{'ridge':.01,'diagnostic_scale':1.})
    elif name=='alieva_multiphase':
        decisions,_=run_alieva(public,query,[budget],0,{'alieva_mode':'published_structure'})
    else:raise ValueError('Unknown published baseline')
    d=decisions[0]
    return {'selected':d['selected_index'],'queries':log,'phases':d['phases'],
            'certificate':False,'baseline_source':d['baseline_source']}


def run_complete_budget_256(plan, eta, observe):
    """Full access: 20 targets receive 12 each plus 16 round-robin repeats."""
    x=np.asarray(plan['features'],float);costs=np.asarray(plan['costs'],float)
    targets=list(plan['targets']);baseline=int(plan['baseline'])
    if len(targets)!=20 or set(plan['accessible'])!=set(targets):
        raise ValueError('This comparison requires the complete 20-target experimental pool')
    query,log=guarded_observer(observe,plan['accessible'],budget=256)
    exp=sorted(targets);ys={i:[] for i in exp}
    for i in exp:
        for _ in range(12):ys[i].append(query(i,len(log)))
    for i in exp[:16]:ys[i].append(query(i,len(log)))
    if any(max(v)-min(v)>1e-8 for v in ys.values()):raise ValueError('Expected deterministic repeats')
    y=[float(np.mean(ys[i])) for i in exp]
    result=identified_intervals(x,exp,y,y,costs,baseline=baseline,targets=targets,structural_bound=float(eta),assumptions_established=False)
    return {'cora':int(result['suggested_index']),'cora_status':result['status'],'queries':log,'certificate':False}


def run_zhu_budget_256(plan, observe):
    """Numerically adapted Zhu fixed-budget procedure, full access only."""
    from cora.benchmarks.zhu_fixed_budget import run_zhu_fixed_budget
    public=public_problem(plan);query,log=guarded_observer(observe,plan['accessible'],budget=256)
    decisions,_=run_zhu_fixed_budget(public,query,[256],0,{'zhu_zeta':1.})
    d=decisions[0]
    return {'selected':d['selected_index'],'queries':log,'subroutines':d['subroutines'],
            'certificate':False,'baseline_source':d['baseline_source'],
            'certificate_scope':d['certificate_scope']}

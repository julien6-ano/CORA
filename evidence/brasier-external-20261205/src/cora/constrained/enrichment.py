"""Outcome-selected local value classes followed by independent falsification.

This is a penalized-residual heuristic, not causal graph recovery. Structural
selection observations never enter organizational proposal fitting.
"""
from dataclasses import dataclass,replace
import numpy as np
from .features import BlockFeatures
from .identifiability import equivalent_models


def budget_split(total):
    if type(total) is not int or total<8:raise ValueError('Budget >=8 required')
    s,v,d=total//4,total//8,total//8
    return {'structure':s,'audit':v,'discovery':d,'confirmation_pairs':(total-s-v-d)//2,
            'unused_rounding':(total-s-v-d)%2}


def _rss(x,y):
    prediction=x@np.linalg.lstsq(x,y,rcond=None)[0]
    return float(np.sum((y-prediction)**2)),int(np.linalg.matrix_rank(x))


def select_structure(base,states,indices,outcomes,sigma,max_pairs=2):
    if not np.isfinite(sigma) or sigma<=0 or not 0<=max_pairs<=2:raise ValueError('Positive established sigma and at most two pairs required')
    indices=np.asarray(indices,int);y=np.asarray(outcomes,float)
    if y.shape!=(len(indices),) or not len(indices) or not np.isfinite(y).all():raise ValueError('Finite structural sample required')
    current=base;events=[]
    for iteration in range(max_pairs):
        x=current.matrix(states);rss,rank=_rss(x[indices],y);candidates=[]
        for pair in current.extensions():
            proposed=BlockFeatures(base.domains,current.pairs+(pair,));z=proposed.matrix(states)
            equivalence=equivalent_models(x,z)
            new_rss,new_rank=_rss(z[indices],y)
            gain=max(0.,rss-new_rss);delta_rank=new_rank-rank
            score=gain/sigma**2-2*delta_rank*np.log(max(len(y),2))
            candidates.append({'pair':list(pair),'rss_reduction':gain,'rank_increase':delta_rank,
                               'score':float(score),'aliases_current_class':equivalence['equivalent_on_catalogue'],
                               'observable_in_structure_sample':delta_rank>0})
        eligible=[c for c in candidates if not c['aliases_current_class'] and c['rank_increase']>0 and c['score']>0]
        event={'iteration':iteration,'candidates':candidates,'selected_pair':None}
        if not eligible:events.append(event);break
        chosen=max(eligible,key=lambda c:(c['score'],tuple(-v for v in c['pair'])))
        pair=tuple(chosen['pair']);event['selected_pair']=list(pair);events.append(event)
        current=BlockFeatures(base.domains,current.pairs+(pair,))
    return current,{'events':events,'selected_pairs':[list(p) for p in current.pairs],
                    'classical_components':'least squares, rank and penalized residual selection',
                    'causal_graph_recovery_claimed':False,'sample_indices':indices.tolist()}


@dataclass(frozen=True)
class SharedCalibration:
    features: BlockFeatures
    structure: dict
    audit: dict
    charged_queries: int
    source: str


def calibrate(base,states,experiments,observe,budget,seed,sigma,source='shared-calibration'):
    from cora.benchmarks.model_audit import residual_test
    split=budget_split(budget);rng=np.random.default_rng(np.random.SeedSequence([seed,budget,431]))
    # Designs depend on public admissibility and seed, never observations.
    s=rng.choice(experiments,split['structure'],replace=True)
    y=np.array([observe(int(i),step,'structure') for step,i in enumerate(s)])
    selected,selection=select_structure(base,states,s,y,sigma)
    v=rng.choice(experiments,split['audit'],replace=True)
    start=len(s);z=np.array([observe(int(i),start+step,'audit') for step,i in enumerate(v)])
    audit=residual_test(selected.matrix(states)[v],z,sigma,.01)
    audit.update(available=audit['residual_dimension']>0,indices=v.tolist(),sample_independent_of_structure=True,
                 model_fixed_before_audit=True,non_rejection_certifies_graph=False)
    return SharedCalibration(selected,selection,audit,len(s)+len(v),source)


def decide(public,states,base,observe,budget,seed,discovery,variant='local',calibration=None):
    from cora.benchmarks.methods import run_method
    from cora.benchmarks.validated_selection import confirmation_bound
    from .identifiability import diagnose
    if discovery not in ('active','uniform','rage') or variant not in ('local','fixed','saturated','quotient_off'):raise ValueError('Unknown constrained method')
    split=budget_split(budget);calls=0
    experiments,targets=public.pools({})
    def query(i,phase):
        nonlocal calls
        if (phase=='discovery' and i not in experiments) or not public.valid[i]:raise ValueError('Forbidden organization query')
        value=float(observe(int(i),calls,phase));calls+=1;return value
    features=base;overhead=0;audit=None;structure=None
    if variant=='local':
        if calibration is None:
            calibration=calibrate(base,states,experiments,lambda i,t,p:query(i,p),budget,seed,public.noise_scale)
        overhead=calibration.charged_queries;features=calibration.features;audit=calibration.audit;structure=calibration.structure
        design=features.matrix(states);discovery_budget=split['discovery']
    elif variant=='saturated':
        design=np.eye(len(states));discovery_budget=budget-2*split['confirmation_pairs']
    else:
        design=features.matrix(states);discovery_budget=budget-2*split['confirmation_pairs']
    metadata=features.metadata() if variant!='saturated' else {'construction':'identity','organizations':len(states)}
    model=replace(public,design=design,feature_kind='constrained_'+variant,feature_metadata=metadata)
    names={'active':'cora_no_confidence','uniform':'factorized_uniform','rage':'rage_budgeted'}
    unsupported=None
    if discovery=='rage':
        diag=diagnose(design,experiments,public.noop)
        # RAGE bridge needs absolute target values in the experimental span.
        if not all(diag['value_identifiable'][i] for i in targets):unsupported='RAGE absolute target span requirement not met'
    if unsupported:
        return {'status':'unsupported','reason':unsupported,'queries':overhead,'decision':None,'audit':audit,'structure':structure,
                'calibration_source':calibration.source if calibration else None}
    before=calls
    callback=getattr(observe,'diagnostic',None)
    if variant=='saturated' and discovery=='active':
        proposal,logs=saturated_proposal(model,lambda i,t:query(i,'discovery'),discovery_budget,seed,callback)
    else:
        proposals,logs=run_method(names[discovery],model,lambda i,t:query(i,'discovery'),[discovery_budget],seed,{'ridge':.01,'diagnostic_scale':1.,'validation_noise_proxy':public.noise_scale,'trace_callback':callback})
        proposal=proposals[-1]
    candidate=proposal['selected_index'];selected=public.noop;confirmation=None
    if candidate!=public.noop:
        differences=[query(candidate,'confirmation')-query(public.noop,'confirmation')-public.costs[candidate]+public.costs[public.noop] for _ in range(split['confirmation_pairs'])]
        mean,radius=confirmation_bound(differences,public.noise_scale,.05)
        confirmation={'mean':mean,'radius':radius,'lower_bound':mean-radius,'pairs':len(differences),
                      'scope':'one expected-value contrast under established independent deployment noise'}
        if mean>radius:selected=candidate
    # With an internally computed calibration, calls already includes overhead.
    actual=calls+(overhead if calibration is not None and before==0 else 0)
    if actual>budget:raise RuntimeError('Budget exceeded')
    return {'status':'completed','queries':actual,'proposal':proposal,'selected_index':int(selected),
            'predictions_before_confirmation':proposal['predictions'],'audit':audit,'structure':structure,
            'confirmation':confirmation,'feature_metadata':metadata,
            'calibration_source':calibration.source if calibration else None,
            'discovery_observations':len(logs),'no_calibration_in_proposal_fit':True}


def saturated_proposal(public,query,budget,seed,callback=None):
    """Exact diagonal-ridge specialization of one-hot minimax acquisition.

    Avoids dense K^3 solves and dense K^2 precision snapshots. Parity with the
    general acquisition is tested; the statistical design is unchanged.
    """
    e,t=public.pools({});n=len(public.bits);counts=np.zeros(n);sums=np.zeros(n);rng=np.random.default_rng(seed)
    logs=[]
    for step in range(budget):
        var=1/(counts+.01);prediction=sums/(counts+.01);radius=np.sqrt(var)
        net=prediction-public.costs;threshold=np.max((net-radius)[t]);plausible=t[(net+radius)[t]>=threshold]
        if len(plausible)<2:plausible=t
        top=sorted(plausible,key=lambda i:(-var[i],i))[:3];scores=[]
        for j in e:
            values=[var[i] for i in top if i!=j]
            if j in plausible:values.append(var[j]/(1+var[j]))
            values=sorted(values,reverse=True)
            scores.append(sum(values[:2]) if len(plausible)>1 else 0.)
        if step==0:index=public.noop if public.noop in e else int(e[0])
        else:
            scores=np.asarray(scores);ties=e[np.isclose(scores,scores.min(),rtol=1e-8,atol=1e-10)];index=int(rng.choice(ties))
        value=query(index,step);counts[index]+=1;sums[index]+=value;logs.append({'index':index,'outcome':value})
        if callback:callback({'kind':'diagonal_saturated_ridge','step':step+1,'predictions':sums/(counts+.01),
                              'diagnostic_radius':np.sqrt(1/(counts+.01)),'precision_diagonal':1/(counts+.01)})
    prediction=sums/(counts+.01)
    return {'selected_index':int(t[np.argmax((prediction-public.costs)[t])]),'predictions':prediction.tolist(),
            'queries':budget,'rank':int(np.count_nonzero(counts))},logs

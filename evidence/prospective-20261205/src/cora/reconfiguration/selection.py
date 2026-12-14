"""Common-budget public proposals followed by fresh, model-free confirmation."""
import numpy as np
from .augmentation import AugmentationProblem,precision
from .certificates import reconstruction,bias_aware_reconstruction


def allocation(features,available,targets,baseline,budget,method,eta,delta,max_rounds,noise_proxy=.5):
    """Deterministic outcome-free allocations. Greedy is deliberately bounded.

    First complete the target span using classical rank/contrast diagnostics;
    then compare single-probe additions by the LP box radius in bounded rounds,
    filling remaining queries round-robin on the selected support.
    """
    from cora.constrained.identifiability import replacement_experiments
    k=len(features);counts=np.zeros(k,int);available=tuple(available)
    support=replacement_experiments(features,available,[],targets,np.ones(k),baseline)['observed'] if method=='box_greedy' else list(available)
    for i in support[:budget]:counts[i]+=1
    queries=int(counts.sum());rounds=0
    if method=='box_greedy':
        while queries<budget and rounds<max_rounds:
            choices=[]
            for i in available:
                c=counts.copy();c[i]+=1
                p=AugmentationProblem(features,available,tuple(targets),c,np.ones(k),np.full(k,noise_proxy),.2,eta,delta,baseline)
                r=precision(p)
                choices.append(((len(r['unsupported_targets']),float('inf') if r['max_radius'] is None else r['max_radius'],i),i))
            i=min(choices)[1];counts[i]+=1;queries+=1;rounds+=1
        support=np.flatnonzero(counts).tolist() or list(available)
    for j in range(budget-queries):counts[support[j%len(support)]]+=1
    return counts,{'method':method,'greedy_rounds':rounds,'outcome_free':True,'optimality_claimed':False,
                   'objective':'coordinate-box radius after span completion; bounded greedy rounds, then uniform support fill'}


def decide(public,observe,method,budget,seed,config):
    """observe(index,phase) supplies fresh outcomes only, no reference arrays."""
    x=np.asarray(public['features'],float);k=len(x);baseline=public['baseline'];targets=public['targets'];e=public['experiment_indices']
    costs=np.array(public['deployment_costs']);delta=config['delta']
    sigma=float(public.get('noise_proxy_normalized',.5)) if public.get('noise_proxy_established',False) else .5
    if not np.isfinite(sigma) or sigma<0:raise ValueError('Established nonnegative noise proxy required')
    if method=='no_op':return {'selected_index':baseline,'proposed_index':baseline,'queries':0,'proposal_queries':0,'confirmation_queries':0,'predictions_before_confirmation':None,'coverage':None}
    n_pair=(budget//2)//2;proposal_budget=budget-2*n_pair
    design_x=np.eye(k) if method=='uniform_direct' else x
    predictions=None;coverage=None;design=None;adaptive=method=='rage_bias';sums=np.zeros(k);counts=np.zeros(k,int);events=[]
    def sample(i):
        v=float(observe(int(i),'proposal'));sums[i]+=v;counts[i]+=1;return v
    if adaptive:
        from cora.benchmarks.problems import PublicProblem
        from cora.benchmarks.methods import run_method
        identifiers=np.arange(k)^baseline;bits=((identifiers[:,None]>>np.arange(max(1,(k-1).bit_length())))&1).astype(int)
        p=PublicProblem('augmentation-v1',bits,costs,np.ones(k,bool),((),),sigma,public['controller'],x,
                        'declared_organization_features',{'construction':'common_public_features'},tuple(e),tuple(targets))
        from cora.benchmarks.rage import experimental_coordinates
        try:experimental_coordinates(x,np.array(e),np.array(targets))
        except ValueError as error:
            events={'status':'unsupported_span','reason':str(error),'queries':0}
        else:
            out,logs=run_method('rage_budgeted',p,lambda i,t:sample(i),[proposal_budget],seed,
                {'rage_delta':delta,'ridge':.01,'diagnostic_scale':1.,'rage_known_cost_offsets':True,
                 'trace_callback':config.get('diagnostic_callback')})
            events={'rage_decisions':out,'rage_phases':logs,'known_offset_adaptation':True,'published_fixed_confidence_guarantee_claimed':False}
    else:
        allocation_counts,design=allocation(design_x,e,targets,baseline,proposal_budget,method,config['assumed_structural_bound'],delta,config['design_max_expansions'],sigma)
        for i in np.flatnonzero(allocation_counts):
            for _ in range(int(allocation_counts[i])):sample(int(i))
    measured=np.flatnonzero(counts)
    if len(measured):
        cov=np.diag(sigma**2/counts[measured])
        if method in ('uniform_bias','box_greedy','rage_bias'):
            rec=bias_aware_reconstruction(design_x,measured,cov,baseline,config['assumed_structural_bound'],delta,targets)
        else:rec=reconstruction(design_x,measured,cov,baseline)
        predictions=rec['weights']@(sums[measured]/counts[measured])
        coverage=rec['identifiable'];eligible=[t for t in targets if coverage[t]]
        # A proposal is empirical whenever structural assumptions are not
        # established, or adaptive data invalidate the fixed-design theorem.
        candidate=max(eligible,key=lambda t:(predictions[t]-costs[t],t==baseline,-t))
        predictions=[float(v) if coverage[i] else None for i,v in enumerate(predictions)]
    else:candidate=baseline
    selected=baseline;confirmation=None;confirmation_queries=0
    if candidate!=baseline and (candidate not in e or baseline not in e):
        confirmation={'available':False,'reason':'candidate/status quo cannot be directly experimented under the declared access pool','pairs':0}
    elif candidate!=baseline:
        candidate_values=[];baseline_values=[]
        for _ in range(n_pair):
            candidate_values.append(float(observe(int(candidate),'confirmation')))
            baseline_values.append(float(observe(int(baseline),'confirmation')))
        diff=float(np.mean(candidate_values)-np.mean(baseline_values)-costs[candidate])
        # Candidate fixed before this independent confirmation. Union bound
        # two bounded [0,1] means; no estimated variance or eta is used.
        radius=2*sigma*np.sqrt(2*np.log(4/delta)/n_pair)
        confirmation_queries=2*n_pair
        confirmation={'available':True,'pairs':n_pair,'mean_net_gain':diff,'radius':radius,'lower':diff-radius,'delta':delta,
                      'scope':'conditional expected-value comparison; independent fresh bounded returns; no path safety claim',
                      'model_free':True,'structural_bound_used':False,'known_noise_proxy':sigma,'noise_provenance':public.get('noise_proxy_provenance','bounded [0,1] returns; proxy 1/2')}
        if diff-radius>0:selected=candidate
    return {'selected_index':int(selected),'proposed_index':int(candidate),'queries':int(counts.sum())+confirmation_queries,
            'method_supported':not (adaptive and events.get('status')=='unsupported_span'),'proposal_queries':int(counts.sum()),'confirmation_queries':confirmation_queries,
            'predictions_before_confirmation':predictions,'coverage':None if coverage is None else coverage.tolist(),
            'counts':counts.tolist(),'design':design,'adaptive_design':adaptive,'events':events,'confirmation':confirmation,
            'proposal_certificate_established':False,'proposal_role':'empirical proposal, or explicit structural-bound sensitivity; adoption uses separate confirmation'}

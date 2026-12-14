"""Independent confirmation of one data-selected candidate, within query budget.
The bound concerns the candidate-minus-status-quo mean, not all model predictions.
"""
import time
import numpy as np


def confirmation_bound(differences, sigma, delta):
    """One-sided Gaussian/sub-Gaussian bound with two independent sigma-noisy arms."""
    differences=np.asarray(differences,float)
    if differences.ndim!=1 or not len(differences) or not np.isfinite(differences).all() or not np.isfinite(sigma) or sigma<0 or not 0<delta<1:
        raise ValueError('Finite samples, known nonnegative noise proxy and delta required')
    mean=float(differences.mean())
    radius=float(2*sigma*np.sqrt(np.log(1/delta)/len(differences)))
    return mean,radius


def run_validated(public,observe,budgets,seed,config):
    from cora.benchmarks.methods import run_method
    delta=float(config.get('validation_delta',.05))
    if not 0<delta<1:raise ValueError('Validation delta must lie in (0,1)')
    fraction=float(config.get('validation_fraction',.5))
    if not 0<fraction<1:raise ValueError('Validation fraction must lie in (0,1)')
    known=bool(config.get('validation_noise_established',False))
    sigma=float(config.get('validation_noise_proxy',public.noise_scale))
    observe_deployment=config.get('validation_observe',observe)
    experiments=set(config.get('experimental_indices',np.flatnonzero(public.valid)))
    decisions=[];logs=[];stream=0
    for checkpoint,budget in enumerate(budgets):
        # Each checkpoint is a standalone equal-budget procedure. Its samples
        # are not reused; this is deliberately reported in coverage metadata.
        start=time.perf_counter()
        used=[]
        model_audit=None
        n=int(budget*fraction)//2
        discovery=budget-2*n
        if discovery<1 or n<1:
            selected=public.noop;prediction=None;radius=None;rank=0;parameters=[];ident=[]
            candidate=public.noop;validation=None;reason='insufficient_confirmation_budget'
        else:
            def sample(index,step):
                nonlocal stream
                outcome=observe(index,stream);stream+=1
                used.append({'step':len(used)+1,'index':int(index),'outcome':float(outcome),'phase':'discovery','checkpoint':budget,'intervention':public.bits[index].tolist(),'admissible':bool(public.valid[index]),'cost':float(public.costs[index]),'policy_version':public.policy_version})
                return outcome
            discovery_method=config.get('validation_discovery_method','cora_no_confidence')
            if config.get('validation_model_audit',False):
                from cora.benchmarks.model_audit import audited_proposal
                fit,model_audit=audited_proposal(public,sample,discovery,seed+checkpoint,config,float(config.get('model_audit_delta',.01))/len(budgets))
            else:
                proposal,_=run_method(discovery_method,public,sample,[discovery],seed+checkpoint,config)
                fit=proposal[-1]
            candidate=fit['selected_index'];prediction=fit['predictions'];radius=fit['diagnostic_radius'];rank=fit['rank'];parameters=fit['parameters'];ident=fit['value_identifiable']
            selected=public.noop;validation=None;reason='candidate_is_status_quo'
            exact=bool(config.get('validation_exact_features',False))
            compositional=bool(config.get('validation_compositional',False)) and exact
            focused=bool(config.get('validation_feasible',False))
            if focused:
                from cora.benchmarks.problems import encode
                from cora.benchmarks.contrast_confirmation import feasible_candidates
                features=public.features
                allowed=np.array(sorted(experiments))
                candidates=feasible_candidates(features,allowed,public.valid,public.noop) if compositional else allowed
                net=np.asarray(prediction)-public.costs
                candidate=int(candidates[np.argmax(net[candidates])])
                reason='candidate_is_status_quo'
            if candidate!=public.noop and compositional:
                from cora.benchmarks.problems import encode
                from cora.benchmarks.contrast_confirmation import confirmation_design, contrast_bound
                features=public.features
                contrast=features[candidate]-features[public.noop]
                if focused:
                    from cora.benchmarks.contrast_confirmation import focused_confirmation_design
                    indices=focused_confirmation_design(features,np.array(sorted(experiments)),contrast,2*n,candidate,public.noop)
                else:
                    indices=confirmation_design(features,np.array(sorted(experiments)),contrast,2*n)
                values=[]
                for index in indices:
                    outcome=float(observe_deployment(index,stream));stream+=1;values.append(outcome)
                    used.append({'step':len(used)+1,'index':index,'outcome':outcome,'phase':'confirmation','checkpoint':budget,'intervention':public.bits[index].tolist(),'admissible':bool(public.valid[index]),'cost':float(public.costs[index]),'policy_version':public.policy_version})
                try:
                    mean,bound=contrast_bound(features[indices],values,contrast,sigma,delta/len(budgets))
                    mean-=public.costs[candidate]-public.costs[public.noop]
                    validation={'net_difference':mean,'radius':bound,'lower_bound':mean-bound,'delta':delta/len(budgets),'mode':'fixed_design_identifiable_contrast','exact_features_established':True,'known_noise_proxy':sigma}
                    if mean-bound>0:selected=candidate;reason='positive_confirmation_lower_bound'
                    else:reason='insufficient_evidence_of_improvement'
                except ValueError as error:
                    if 'not identifiable' not in str(error):raise
                    reason='confirmation_contrast_not_identifiable'
            elif candidate not in experiments:reason='candidate_not_experimentally_executable'
            elif candidate!=public.noop:
                differences=[]
                for repeat in range(n):
                    pair=[]
                    for index in (candidate,public.noop):
                        outcome=float(observe_deployment(index,stream));stream+=1;pair.append(outcome)
                        used.append({'step':len(used)+1,'index':int(index),'outcome':outcome,'phase':'confirmation','checkpoint':budget,'intervention':public.bits[index].tolist(),'admissible':bool(public.valid[index]),'cost':float(public.costs[index]),'policy_version':public.policy_version})
                    differences.append(pair[0]-pair[1]-public.costs[candidate]+public.costs[public.noop])
                mean,bound=confirmation_bound(differences,sigma,delta/len(budgets))
                validation={'net_difference':mean,'radius':bound,'lower_bound':mean-bound,'pairs':n,'delta':delta/len(budgets),'known_noise_proxy':sigma,'noise_hypotheses_established':known,'differences':differences}
                if mean-bound>0:selected=candidate;reason='positive_confirmation_lower_bound'
                else:reason='insufficient_evidence_of_improvement'
        decisions.append({'budget':budget,'selected_index':int(selected),'proposed_index':int(candidate),'predictions':prediction,'diagnostic_radius':radius,'rank':rank,'parameters':parameters,'value_identifiable':ident,'queries':len(used),'experiment_cost':sum(x['cost'] for x in used),'wall_seconds':time.perf_counter()-start,'certified':known and validation is not None,'certificate_scope':'expected net improvement of one independently confirmed candidate; compositional mode additionally requires exact deployed features; fixed deployed context and independent known-proxy sub-Gaussian noise required; excludes model-prediction coverage and trajectory safety','validation':validation,'model_audit':model_audit,'adoption_reason':reason,'checkpoint_protocol':'independent procedure at each total budget; no cross-checkpoint reuse'})
        logs.extend(used)
    return decisions,logs

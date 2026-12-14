"""Independent fixed-design falsification of the supplied interaction model.

Passing a residual test does not certify a graph. Rejection expands to the full
finite intervention model. All audit experiments count against discovery budget.
The null threshold uses the sub-Gaussian quadratic-form bound, not adaptive OLS
residuals or oracle knowledge of missing interactions.
"""
from dataclasses import replace
import numpy as np
from cora.features import FeatureEncoder
from cora.benchmarks.problems import encode


def residual_test(x,y,sigma,delta):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if x.ndim!=2 or y.shape!=(len(x),) or sigma<0 or not np.isfinite(sigma) or not 0<delta<1 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Invalid fixed-design residual audit')
    u,singular,_=np.linalg.svd(x,full_matrices=True)
    rank=int(np.sum(singular>max(x.shape)*np.finfo(float).eps*singular[0]))
    residual=u[:,rank:].T@y
    dimension=len(residual);t=np.log(1/delta)
    threshold=float(sigma**2*(dimension+2*np.sqrt(dimension*t)+2*t)) if dimension else 0.
    energy=float(residual@residual)
    return {'rejected':dimension>0 and energy>threshold+1e-8,'residual_dimension':dimension,
            'residual_energy':energy,'threshold':threshold,'delta':delta,
            'interpretation':'rejection witnesses inadequacy on probed interventions; non-rejection does not certify global structural correctness'}


def audited_proposal(public,observe,budget,seed,config,delta):
    from cora.benchmarks.methods import run_method,ridge_fit,acquisition
    allowed=np.flatnonzero(public.valid)
    experiments=np.asarray(config.get('experimental_indices',allowed))
    if set(experiments)!=set(allowed):
        raise ValueError('Audited discovery currently requires identical experimental and decision sets')
    f=public.features;rank=np.linalg.matrix_rank(f[allowed])
    calibration_budget=budget//3
    calibration=min(len(allowed),calibration_budget)
    known=bool(config.get('validation_noise_established',False))
    if not known or rank==len(allowed) or calibration<=rank:
        proposal,_=run_method(config.get('validation_discovery_method','cora_no_confidence'),public,observe,[budget],seed,config)
        return proposal[-1],{'performed':False,'reason':'unknown_noise_proxy' if not known else 'saturated_model' if rank==len(allowed) else 'insufficient_fixed_design_budget'}
    rng=np.random.default_rng(seed)
    design=np.r_[public.noop,rng.permutation(allowed[allowed!=public.noop])[:calibration-1]]
    repeats=max(1,calibration_budget//calibration)
    queried=np.repeat(design,repeats).tolist()
    outcomes=[float(observe(int(index),step)) for step,index in enumerate(queried)]
    means=np.asarray(outcomes).reshape(calibration,repeats).mean(1)
    sigma=config.get('validation_noise_proxy',public.noise_scale)/np.sqrt(repeats)
    audit=residual_test(f[design],means,sigma,delta)
    audit.update(performed=True,design_indices=design.tolist(),calibration_queries=calibration,
                 original_parameters=f.shape[1],promoted_to_full_model=audit['rejected'],
                 calibration_points=calibration,calibration_repetitions=repeats,
                 mean_noise_proxy=float(sigma))
    audit['calibration_queries']=len(queried)
    if audit['rejected']:
        public=replace(public,design=np.eye(len(public.bits)),feature_kind='saturated_organizations',feature_metadata={'construction':'identity','reason':'audit_rejection','organizations':len(public.bits)}) if public.design is not None else replace(public,family=FeatureEncoder.from_hyperedges(public.bits.shape[1],(tuple(range(public.bits.shape[1])),)).family)
        f=public.features
    audit['model_parameters']=f.shape[1]
    for step in range(len(queried),budget):
        fit=ridge_fit(f,queried,outcomes,config['ridge'],config['diagnostic_scale'])
        if config.get('validation_discovery_method')=='factorized_uniform':
            index=int(rng.choice(experiments))
        else:
            scores=acquisition(f,fit,allowed,public.costs,experimental=experiments)
            tied=experiments[np.isclose(scores,scores.min(),rtol=1e-8,atol=1e-10)]
            index=int(rng.choice(tied))
        queried.append(index);outcomes.append(float(observe(index,step)))
    fit=ridge_fit(f,queried,outcomes,config['ridge'],config['diagnostic_scale'])
    candidate=int(allowed[np.argmax((fit.prediction-public.costs)[allowed])])
    return {'selected_index':candidate,'predictions':fit.prediction.tolist(),'diagnostic_radius':fit.radius.tolist(),
            'rank':fit.rank,'parameters':fit.parameters,'value_identifiable':fit.identifiable.tolist()},audit

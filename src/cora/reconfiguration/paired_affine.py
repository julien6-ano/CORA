"""Fixed-design CORA affine reconstruction for common episode streams.

Every weight is fixed before any return is used. Each episode column must be an
independent draw from the same scene-conditional law; organization rows may be
arbitrarily dependent. Returned bounds are conditional on H3 and the supplied
bounded support, and on the stated sampling assumptions. The final physical
clipping also assumes mean returns in [0,1] for every target, including targets
that were not tested. They do not authorize physical deployment and are
numerical, not exact-arithmetic certificates.
"""
from __future__ import annotations

import math
import numpy as np
from .box_reconstruction import affine_box_intervals


def paired_affine_intervals(features, experiments, returns, costs, structural_bound,
                            baseline=0, targets=None, delta=.05, method='bernstein'):
    """Simultaneous fixed-sample net-gain intervals over a fixed target family.

    ``returns[j,k]`` is the [0,1]-bounded outcome of experiment ``j`` under
    episode stream ``k``.  Input row order equals ``experiments``.  Weights
    solve a deterministic public Hoeffding/structural trade-off: they are *not*
    tuned to the observed sample variance, values, or any reference outcomes.
    Empirical Bernstein (two-sided; union bound) may then use the sample
    variance of the already-fixed weighted episode variable.
    """
    x=np.asarray(features,dtype=float)
    if x.ndim!=2 or len(x)<1 or not np.isfinite(x).all():
        raise ValueError('features must be a finite matrix')
    z=np.asarray(returns,dtype=float)
    if z.ndim!=2 or z.shape[0]!=len(experiments) or z.shape[1]<2 or not np.isfinite(z).all() or np.any((z<0)|(z>1)):
        raise ValueError('returns must be a finite experiment-by-episode matrix in [0,1] with n >= 2')
    if isinstance(delta,(bool,np.bool_)) or not isinstance(delta,(int,float,np.number)) or not 0<float(delta)<1:
        raise ValueError('delta must be in (0,1)')
    if method not in ('hoeffding','bernstein'):
        raise ValueError('unknown confidence method')
    t=list(range(len(x))) if targets is None else list(targets)
    m=max(1,len(t)-1); n=z.shape[1]
    # This coefficient construction depends on n, declared H3 and public X
    # only. Zero means enforce no accidental access to observed outcomes.
    rho=math.sqrt(math.log(2*m/float(delta))/(2*n))
    fixed=affine_box_intervals(x,experiments,np.zeros(len(experiments)),
        np.full(len(experiments),rho),costs,structural_bound,baseline=baseline,targets=t)
    c=np.asarray(costs,dtype=float)
    alpha_log=math.log((4 if method=='bernstein' else 2)*m/float(delta))
    out=[]
    for r in fixed['intervals']:
        target=r['target']
        if not r['identifiable']:
            out.append({**r,'statistical_lower':None,'statistical_upper':None,'sample_variance':None})
            continue
        a=np.asarray(r['weights']); weighted=a@z; width=float(np.abs(a).sum())
        v=float(np.var(weighted,ddof=1)); mean=float(np.mean(weighted))
        if method=='hoeffding': radius=width*math.sqrt(alpha_log/(2*n))
        else: radius=math.sqrt(2*v*alpha_log/n)+7*width*alpha_log/(3*(n-1))
        stat_lo=max(float(np.minimum(a,0).sum()),mean-radius)
        stat_hi=min(float(np.maximum(a,0).sum()),mean+radius)
        structural=float(structural_bound)*r['bias_amplification']
        lower=max(-1.-float(c[target]),stat_lo-float(c[target])-structural)
        upper=min(1.-float(c[target]),stat_hi-float(c[target])+structural)
        if target==baseline: mean=lower=upper=radius=v=structural=0.
        if lower>upper+1e-8:
            raise RuntimeError('Empty intersection of presumed valid physical and reconstructed bounds')
        out.append({'target':target,'identifiable':True,'weights':r['weights'],
            'center':mean-float(c[target]),'lower':lower,'upper':upper,
            'statistical_lower':stat_lo,'statistical_upper':stat_hi,
            'sample_variance':v,'unclipped_statistical_radius':radius,
            'structural_radius':structural,'bias_amplification':r['bias_amplification']})
    eligible=[r for r in out if r['identifiable']]
    best=max(r['lower'] for r in eligible)
    chosen=int(baseline) if best<=1e-8 else min(r['target'] for r in eligible if r['lower']>=best-1e-8)
    return {'intervals':out,'suggested_index':chosen,'method':method,'delta':float(delta),
        'family_size':m,'episodes':n,'weights_use_outcomes':False,
        'status':fixed['status'],'solver_diagnostics':fixed['solver_diagnostics'],
        'formal_arithmetic_verified':False,'adoption_authorized':False,
    'scope':'fixed-sample simultaneous family, conditional on H3, [0,1] mean returns for all targets and scene-conditional iid episode streams'}

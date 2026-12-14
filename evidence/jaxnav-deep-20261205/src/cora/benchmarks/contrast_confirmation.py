"""Independent fixed-design OLS confirmation of one identifiable value contrast.
Exact linear features and known sub-Gaussian noise are required; no ridge bias.
"""
import numpy as np


def contrast_bound(x,y,contrast,sigma,delta):
    x,y,contrast=np.asarray(x,float),np.asarray(y,float),np.asarray(contrast,float)
    if x.ndim!=2 or y.shape!=(len(x),) or contrast.shape!=(x.shape[1],) or not len(x) or sigma<0 or not np.isfinite(sigma) or not 0<delta<1 or not all(np.isfinite(a).all() for a in (x,y,contrast)):
        raise ValueError('Invalid confirmation data')
    inverse=np.linalg.pinv(x)
    if np.linalg.norm(contrast-contrast@inverse@x)>1e-7:
        raise ValueError('Decision contrast is not identifiable')
    weights=contrast@inverse
    return float(weights@y),float(sigma*np.linalg.norm(weights)*np.sqrt(2*np.log(1/delta)))


def confirmation_design(features,allowed,contrast,count):
    """Deterministic fixed design chosen before any confirmation observation."""
    selected=[];p=features.shape[1];basis=np.empty((0,p))
    for _ in range(count):
        residual=features[allowed]-(features[allowed]@np.linalg.pinv(basis)@basis if len(basis) else 0)
        norms=np.linalg.norm(residual,axis=1)
        if norms.max()>1e-7:
            idx=int(allowed[np.argmax(norms)])
        else:
            scores=[]
            for index in allowed:
                x=np.vstack((basis,features[index]));inv=np.linalg.pinv(x)
                scores.append(np.linalg.norm(contrast@inv)**2)
            idx=int(allowed[np.argmin(scores)])
        selected.append(idx);basis=np.vstack((basis,features[idx]))
    return selected


def feasible_candidates(features, allowed, valid, noop):
    """Decisions whose differences are identifiable from executable experiments."""
    projector = np.linalg.pinv(features[allowed]) @ features[allowed]
    contrasts = features - features[noop]
    return np.flatnonzero(valid & (np.linalg.norm(contrasts - contrasts @ projector, axis=1) < 1e-7))


def focused_confirmation_design(features, allowed, contrast, count, candidate=None, noop=None):
    """Choose a contrast-focused design before outcomes; include direct comparison.

    Prefer direct comparison when executable. Otherwise compare fixed designs
    using their exact OLS variance, never their outcomes.
    A rank-expanding fallback retains the existing general-span construction.
    """
    if candidate in allowed and noop in allowed:
        return [int(candidate) if i % 2 == 0 else int(noop) for i in range(count)]
    alternatives = [confirmation_design(features, allowed, contrast, count)]
    selected = []
    basis = np.empty((0, features.shape[1]))
    for _ in range(count):
        scores = []
        for index in allowed:
            x = np.vstack((basis, features[index]))
            inverse = np.linalg.pinv(x)
            residual = np.linalg.norm(contrast - contrast @ inverse @ x)
            variance = np.linalg.norm(contrast @ inverse) ** 2
            scores.append((residual, variance))
        # Near-identical floating-point projections must not break variance ties.
        residuals = np.array([s[0] for s in scores])
        eligible = np.flatnonzero(residuals <= residuals.min() + 1e-9)
        winner = eligible[np.argmin([scores[i][1] for i in eligible])]
        index = int(allowed[winner])
        selected.append(index)
        basis = np.vstack((basis, features[index]))
    alternatives.append(selected)
    variances = []
    for design in alternatives:
        x = features[design]
        inverse = np.linalg.pinv(x)
        identifiable = np.linalg.norm(contrast - contrast @ inverse @ x) < 1e-7
        variances.append(np.linalg.norm(contrast @ inverse) ** 2 if identifiable else np.inf)
    return alternatives[int(np.argmin(variances))]

"""Paper-based fixed-budget baselines, with explicit applicability checks.

OD-LinBAI: Yang & Tan, arXiv:2105.13017, Algorithm 1 / Equation (1).
Sequential Halving: Karnin, Koren & Somekh, ICML 2013, Algorithm 2.
Numerical G-designs use the epsilon-approximate variant of OD-LinBAI.
No published guarantee is claimed under a misspecified linear model.
"""
import math
import time
from functools import lru_cache
import numpy as np


def reduced_features(features):
    _, singular, vt = np.linalg.svd(features, full_matrices=False)
    rank = int(np.sum(singular > max(features.shape) * np.finfo(float).eps * singular[0]))
    return features @ vt[:rank].T


@lru_cache(maxsize=256)
def _g_design(shape, values, tolerance):
    x = np.frombuffer(values, dtype=np.float64).reshape(shape)
    weights = np.full(len(x), 1 / len(x))
    rank = x.shape[1]
    for iteration in range(10000):
        inverse = np.linalg.inv(x.T @ (weights[:, None] * x))
        leverage = np.einsum('ij,jk,ik->i', x, inverse, x)
        epsilon = float(leverage.max() / rank - 1)
        if epsilon <= tolerance:
            return weights, epsilon, iteration
        weights *= leverage / rank
        weights /= weights.sum()
    raise RuntimeError('G-design did not reach the declared approximation tolerance')


def g_design(features, tolerance=.02):
    x = np.ascontiguousarray(features, dtype=np.float64)
    weights, epsilon, iterations = _g_design(x.shape, x.tobytes(), tolerance)
    return weights.copy(), epsilon, iterations


def compact_design(features, weights):
    """Caratheodory reduction preserving normalization and information matrix.

    For the intercept-containing CORA features, normalization is already a
    linear functional of the outer products, allowing at most d(d+1)/2 points.
    Reject geometries where that prerequisite fails instead of altering budget.
    """
    weights=weights.copy();dimension=features.shape[1]
    bound=dimension*(dimension+1)//2
    before=features.T@(weights[:,None]*features)
    while np.count_nonzero(weights)>bound:
        support=np.flatnonzero(weights>0);x=features[support]
        outer=np.stack([x[:,i]*x[:,j] for i in range(dimension) for j in range(i,dimension)])
        constraints=np.vstack((np.ones(len(x)),outer))
        _,singular,vt=np.linalg.svd(constraints,full_matrices=True)
        rank=int(np.sum(singular>max(constraints.shape)*np.finfo(float).eps*singular[0]))
        if rank>=len(support):
            raise ValueError('Cannot preserve the G-design with the paper support bound for this geometry')
        direction=vt[rank];positive=direction>1e-12
        step=np.min(weights[support][positive]/direction[positive])
        weights[support]-=step*direction
        weights[np.abs(weights)<1e-12]=0
        if weights.min() < -1e-10:raise RuntimeError('Invalid sparse design weights')
    if not np.allclose(features.T@(weights[:,None]*features),before,rtol=1e-8,atol=1e-9) or not np.isclose(weights.sum(),1):
        raise RuntimeError('Sparse design changed the information matrix')
    return weights


def run_published(name, public, observe, budgets, seed, config):
    from cora.benchmarks.problems import encode
    from cora.benchmarks.methods import ridge_fit
    experimental,allowed=public.pools(config)
    if set(experimental) != set(allowed):
        raise ValueError(f'{name} requires the same experimental and decision sets; use a transductive baseline instead')
    features = public.features if name == 'od_linbai' else np.eye(len(public.bits))
    # Known additive edit costs preserve linearity. Reject arbitrary costs.
    if name == 'od_linbai' and not np.allclose(features @ np.linalg.lstsq(features, public.costs, rcond=None)[0], public.costs):
        raise ValueError('OD-LinBAI requires costs representable in the supplied features')
    decisions, logs = [], []
    stream = 0
    for budget in budgets:
        start = time.perf_counter()
        active = allowed.copy()
        initial_dimension = reduced_features(features[active]).shape[1]
        if initial_dimension < 2:
            raise ValueError('Published baseline protocol requires effective dimension >= 2')
        rounds = math.ceil(math.log2(initial_dimension))
        if name == 'od_linbai':
            reserve = min(len(active), initial_dimension * (initial_dimension + 1) // 2)
            reserve += sum(math.ceil(initial_dimension / 2**r) for r in range(1, rounds))
            phase_mass = (budget - reserve) / rounds
            if phase_mass <= 0:
                raise ValueError(f'OD-LinBAI budget {budget} is insufficient; must exceed rounding reserve {reserve}')
        elif budget < len(active) * rounds:
            raise ValueError('Sequential Halving budget must give every active arm at least one sample per initial phase allocation')
        indices, outcomes, phases = [], [], []
        for phase in range(1, rounds + 1):
            x = reduced_features(features[active])
            if name == 'od_linbai':
                weights, epsilon, iterations = g_design(x)
                if phase == 1:weights=compact_design(x,weights)
                allocations = np.ceil(weights * phase_mass).astype(int)
            else:
                epsilon, iterations = None, 0
                allocations = np.full(len(active), budget // (rounds * len(active)), dtype=int)
            if len(indices) + allocations.sum() > budget:
                raise RuntimeError('Published baseline allocation exceeded total budget')
            phase_indices, phase_rewards = [], []
            for index, repetitions in zip(active, allocations):
                for _ in range(int(repetitions)):
                    outcome = float(observe(int(index), stream))
                    stream += 1
                    if not np.isfinite(outcome):
                        raise ValueError('Nonfinite experimental outcome')
                    indices.append(int(index)); outcomes.append(outcome)
                    phase_indices.append(int(index)); phase_rewards.append(outcome - public.costs[index])
                    logs.append({'step':len(indices),'checkpoint':budget,'index':int(index),
                                 'outcome':outcome,'phase':phase,'intervention':public.bits[index].tolist(),
                                 'admissible':True,'cost':float(public.costs[index]),'policy_version':public.policy_version})
            lookup = {int(index): i for i,index in enumerate(active)}
            observed_x = x[[lookup[index] for index in phase_indices]]
            if np.linalg.matrix_rank(observed_x)!=x.shape[1]:
                raise RuntimeError('Phase design does not identify its active span')
            theta = np.linalg.lstsq(observed_x, phase_rewards, rcond=None)[0]
            estimates = x @ theta
            keep = math.ceil(initial_dimension / 2**phase)
            # Deterministic ties; no access to evaluation truth.
            ordered = np.argsort(-estimates, kind='stable')
            phases.append({'phase':phase,'active_indices':active.tolist(),'allocations':allocations.tolist(),
                           'effective_dimension':x.shape[1],'g_design_epsilon':epsilon,
                           'design_iterations':iterations,'remaining':keep})
            active = active[ordered[:keep]]
        fit = ridge_fit(features, indices, outcomes, config['ridge'], config['diagnostic_scale'])
        decisions.append({'budget':budget,'selected_index':int(active[0]),'predictions':fit.prediction.tolist(),
                          'diagnostic_radius':fit.radius.tolist(),'rank':fit.rank,'parameters':fit.parameters,
                          'value_identifiable':fit.identifiable.tolist(),'certified':False,'queries':len(indices),
                          'experiment_cost':float(public.costs[indices].sum()),'wall_seconds':time.perf_counter()-start,
                          'phases':phases,'checkpoint_protocol':'independent procedure at each total budget; no cross-checkpoint reuse',
                          'baseline_source':'arXiv:2105.13017 Algorithm 1, epsilon-approximate design' if name=='od_linbai' else 'Karnin et al. ICML 2013 Algorithm 2'})
    return decisions, logs

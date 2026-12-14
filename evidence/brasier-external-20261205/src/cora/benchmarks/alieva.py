"""Alieva et al. (ICML 2021), explicit approximate design and adaptations.

The published method is LinearExploration, Algorithms 1--2, https://proceedings.mlr.press/v139/alieva21a.html.
No original theorem is claimed: continuous design and deterministic rounding are
numerical substitutes for OptDesign.  The transductive single-phase mode is a
separate exploratory adaptation, not the published multi-round algorithm.
"""
from functools import lru_cache
import math
import time

import numpy as np
from scipy.linalg import qr
from scipy.optimize import minimize


def _coordinates(features, experiments, targets):
    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('Finite two-dimensional features required')
    _, s, vt = np.linalg.svd(x[experiments], full_matrices=False)
    if not len(s) or s[0] == 0:
        raise ValueError('Experimental feature span is empty')
    rank = int(np.sum(s > max(x[experiments].shape) * np.finfo(float).eps * s[0]))
    basis = vt[:rank].T
    z = x[targets]
    if np.max(np.linalg.norm(z - z @ basis @ basis.T, axis=1), initial=0.) > 1e-8:
        raise ValueError('Target values outside experimental feature span')
    return x @ basis


def _contrast_matrix(z):
    i, j = np.triu_indices(len(z), 1)
    return z[i] - z[j]


def _max_contrast_variance(x, z, counts):
    m = x.T @ (np.asarray(counts)[:, None] * x)
    differences = _contrast_matrix(z)
    if not len(differences):
        return 0.
    inverse = np.linalg.pinv(m)
    residual = differences - differences @ inverse @ m
    if np.max(np.linalg.norm(residual, axis=1), initial=0.) > 1e-8:
        return float('inf')
    solved = differences @ inverse
    return float(np.max(np.einsum('ij,ij->i', differences, solved)))


@lru_cache(maxsize=256)
def _continuous(shape_x, bytes_x, shape_z, bytes_z):
    x = np.frombuffer(bytes_x, np.float64).reshape(shape_x)
    z = np.frombuffer(bytes_z, np.float64).reshape(shape_z)
    differences = _contrast_matrix(z)
    if not len(differences):
        return tuple(np.ones(len(x)) / len(x)), 0., True
    uniform = np.full(len(x), 1. / len(x))
    initial = _max_contrast_variance(x, z, uniform)

    def constraint(wt):
        weights, t = wt[:-1], wt[-1]
        mat = x.T @ (weights[:, None] * x)
        solved = np.linalg.solve(mat, differences.T).T
        return t - np.einsum('ij,ij->i', differences, solved)

    def constraint_jac(wt):
        mat = x.T @ (wt[:-1, None] * x)
        solved = np.linalg.solve(mat, differences.T).T
        return np.column_stack(((solved @ x.T)**2, np.ones(len(differences))))

    res = minimize(lambda wt: wt[-1], np.r_[uniform, initial * 1.001],
                   jac=lambda wt: np.r_[np.zeros(len(x)), 1.], method='SLSQP',
                   bounds=[(1e-9, 1.)] * len(x) + [(0., None)],
                   constraints=[{'type': 'eq', 'fun': lambda wt: wt[:-1].sum() - 1.,
                                 'jac': lambda wt: np.r_[np.ones(len(x)), 0.]},
                                {'type': 'ineq', 'fun': constraint, 'jac': constraint_jac}],
                   options={'maxiter': 300, 'ftol': 1e-8})
    weights = np.maximum(res.x[:-1], 0.) if np.isfinite(res.x).all() else uniform
    weights /= weights.sum()
    value = _max_contrast_variance(x, z, weights)
    # Never accept a numerical optimizer result worse than the starting design.
    if not np.isfinite(value) or value > initial + 1e-7:
        weights, value = uniform, initial
    return tuple(weights), value, bool(res.success)


def contrast_design(experimental_features, target_features):
    x = np.ascontiguousarray(experimental_features, dtype=np.float64)
    z = np.ascontiguousarray(target_features, dtype=np.float64)
    if x.ndim != 2 or z.ndim != 2 or x.shape[1] != z.shape[1] or not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError('Incompatible finite design geometry')
    if np.linalg.matrix_rank(x) < x.shape[1]:
        raise ValueError('Design coordinates must have full experimental rank')
    weights, value, success = _continuous(x.shape, x.tobytes(), z.shape, z.tobytes())
    return np.array(weights), value, success


def _integer_design(x, weights, total):
    # QR chooses an identifiable seed; the remaining counts approximate weights.
    rank = x.shape[1]
    if total < rank:
        raise ValueError(f'Phase budget {total} below experimental rank {rank}')
    _, _, piv = qr(x.T, pivoting=True, mode='economic')
    counts = np.zeros(len(x), dtype=int)
    counts[piv[:rank]] = 1
    for _ in range(total - rank):
        # Largest current gap to the ideal final allocation.
        counts[int(np.argmax(total * weights - counts))] += 1
    if counts.sum() != total or np.linalg.matrix_rank(x[counts > 0]) != rank:
        raise RuntimeError('Rounded design lost rank or budget')
    return counts


def run_alieva(public, observe, budgets, seed, config):
    """Return decisions and logs with the same public interface as run_rage.

    `published_structure` follows Algorithms 1--2 in phase logic with approximate
    design/rounding and same measurement/candidate arms. `single_phase_transductive`
    uses all budget at once and permits distinct sets; it is not LinearExploration.
    """
    del seed  # Deterministic design; callback owns random episode allocation.
    mode = config.get('alieva_mode', 'published_structure')
    if mode not in ('published_structure', 'single_phase_transductive'):
        raise ValueError('Unknown Alieva mode')
    experiments, targets = public.pools(config)
    if len(targets) < 2:
        raise ValueError('At least two decision candidates required')
    if mode == 'published_structure' and set(experiments) != set(targets):
        raise ValueError('Published LinearExploration requires same experimental and decision sets')
    features = _coordinates(public.features, experiments, targets)
    x = features[experiments]
    costs = np.asarray(public.costs, dtype=float)
    relevant = np.unique(np.r_[experiments, targets])
    cost_beta = np.linalg.lstsq(features[relevant], costs[relevant], rcond=None)[0]
    cost_representable = bool(np.allclose(features[relevant] @ cost_beta, costs[relevant], rtol=0., atol=1e-8))
    # Integer handling is explicit: 20 targets use ceil(log2 20) phases and
    # keep ceil(|S|/2); the paper assumes powers of 2 for simplicity.
    rounds = math.ceil(math.log2(len(targets))) if mode == 'published_structure' else 1
    decisions, logs = [], []
    stream = 0
    for raw_budget in budgets:
        if isinstance(raw_budget, bool) or int(raw_budget) != raw_budget or raw_budget < 1:
            raise ValueError('Positive integer budget required')
        budget = int(raw_budget)
        per_round = budget // rounds
        if per_round < x.shape[1]:
            raise ValueError(f'Phase budget {per_round} below experimental rank {x.shape[1]}; {rounds} phases need at least {rounds*x.shape[1]} calls')
        active = targets.copy()
        phases, indices, outcomes = [], [], []
        t0 = time.perf_counter()
        for phase in range(1, rounds + 1):
            if len(active) <= 1:
                break
            weights, continuous_value, success = contrast_design(x, features[active])
            counts = _integer_design(x, weights, per_round)
            # Algorithm 2 compares with balanced sampling of candidates if N>|S|.
            # This option is only available when candidates can all be measured.
            alternative_used = False
            if mode == 'published_structure' and per_round > len(active):
                alt = np.zeros(len(experiments), int)
                lookup = {int(idx): j for j, idx in enumerate(experiments)}
                for k in range(per_round):
                    alt[lookup[int(active[k % len(active)])]] += 1
                if _max_contrast_variance(x, features[active], alt) < _max_contrast_variance(x, features[active], counts):
                    counts, alternative_used = alt, True
            phase_idx, phase_y = [], []
            for index, n in zip(experiments, counts):
                for _ in range(int(n)):
                    y = float(observe(int(index), stream))
                    stream += 1
                    if not np.isfinite(y):
                        raise ValueError('Non-finite experiment outcome')
                    indices.append(int(index)); outcomes.append(y)
                    phase_idx.append(int(index)); phase_y.append(y)
                    logs.append({'step': len(indices), 'checkpoint': budget,
                                 'index': int(index), 'outcome': y, 'phase': phase,
                                 'intervention': public.bits[index].tolist(),
                                 'admissible': True, 'cost': float(costs[index]),
                                 'policy_version': public.policy_version})
            phase_x = features[phase_idx]
            # A balanced candidate design can be singular in directions common to
            # all active candidates. Minimum-norm OLS is the paper's prescription.
            theta = np.linalg.lstsq(phase_x, phase_y, rcond=None)[0]
            score = features[active] @ theta - costs[active]
            order = np.argsort(-score, kind='stable')
            keep = math.ceil(len(active) / 2) if mode == 'published_structure' else 1
            before = active.copy()
            active = active[order[:keep]]
            phases.append({'phase': phase, 'active_before': before.tolist(),
                           'active_after': active.tolist(), 'counts': counts.tolist(),
                           'continuous_objective': continuous_value,
                           'continuous_optimizer_converged': success,
                           'rounded_objective': _max_contrast_variance(x, features[before], counts),
                           'balanced_candidate_design': alternative_used,
                           'phase_rank': int(np.linalg.matrix_rank(phase_x))})
        decisions.append({'budget': budget, 'selected_index': int(active[0]),
                          'queries': len(indices), 'certified': False, 'phases': phases,
                          'wall_seconds': time.perf_counter() - t0,
                          'experiment_cost': float(costs[indices].sum()),
                          'theorem_budget_threshold': float(45*x.shape[1]*math.log2(len(targets))),
                          'mode': mode, 'experimental_rank': x.shape[1],
                          'known_costs_in_linear_span': cost_representable,
                          'baseline_source': 'Alieva et al. ICML 2021 Algorithms 1-2, approximate design and rounding'
                              if mode == 'published_structure' else
                              'Alieva-inspired single-phase transductive design; not published LinearExploration',
                          'certificate_scope': 'No published identification or safety guarantee under these numerical and protocol adaptations'})
    return decisions, logs

"""Zhu, Katz-Samuels & Nowak (AISTATS 2022), Algorithms 3--4.

The authors' public code implements the fixed-confidence procedure, not these
fixed-budget algorithms. This is a separate paper-based implementation, with
approximate numerical optimal designs and QR integer rounding. Consequently no
published probability guarantee is asserted for this implementation.
"""
import math
import time
import numpy as np
from cora.benchmarks.alieva import contrast_design, _integer_design


def _w_floor(t):
    """Integer floor of p satisfying p*2**p=t, without numerical Lambert W."""
    p = 0
    while (p + 1) * 2 ** (p + 1) <= t:
        p += 1
    return p


def _rounding_requirement(d, zeta):
    return (d*d + d + 2) / zeta


def _schedule(budget, dimensions, zeta):
    """Preflight every GEMS-b invocation before acquiring any outcomes."""
    if isinstance(budget, bool) or int(budget) != budget or budget < 1:
        raise ValueError('Positive integer budget required')
    half = int(budget) // 2
    p = _w_floor(half)
    if p < 1:
        raise ValueError('Budget too small for Zhu selection grid')
    tprime = half / p
    schedule = []
    for i in range(1, p + 1):
        b = 2 ** i
        q = _w_floor(tprime / b)
        if q < 1:
            raise ValueError('Budget too small for Zhu inner grid')
        tdouble = tprime / q
        for j in range(1, q + 1):
            n = 2 ** j
            per_round = int(tdouble // n)
            feasible = [d for d in range(1, dimensions + 1)
                        if _rounding_requirement(d, zeta) <= per_round]
            if not feasible:
                raise ValueError(f'Budget {budget} infeasible: Zhu subroutine ({i},{j}) '
                                 f'has {per_round} calls per round, below r_1={_rounding_requirement(1,zeta):g}')
            schedule.append({'i': i, 'j': j, 'B': b, 'n': n,
                             'per_round': per_round, 'max_dimension': max(feasible)})
    return half, schedule


def run_zhu_fixed_budget(public, observe, budgets, seed, config):
    """Run paper Algorithms 3--4 with a fresh validation bank.

    Requires target candidates among experimental arms and full-rank ordered
    feature prefixes with a constant first coordinate. These are explicit
    restrictions; ordered model classes are not invariant under reordering.
    """
    del seed
    xall = np.asarray(public.features, dtype=float)
    exp, targets = public.pools(config)
    if not set(targets) <= set(exp):
        raise ValueError('Zhu fixed-budget validation requires every target to be experimentally accessible (Z subset X)')
    if len(targets) < 2 or xall.ndim != 2 or not np.isfinite(xall).all():
        raise ValueError('At least two targets and finite features required')
    x = xall[exp]
    if np.ptp(x[:, 0]) > 1e-10 or abs(x[0, 0]) < 1e-12:
        raise ValueError('Zhu preflight requires a nonzero constant first feature')
    if np.linalg.matrix_rank(x) < x.shape[1]:
        raise ValueError('Zhu ordered features must have full experimental column rank; no SVD reorder of model hierarchy')
    costs = np.asarray(public.costs, dtype=float)
    zeta = float(config.get('zhu_zeta', 1.))
    if not np.isfinite(zeta) or zeta <= 0:
        raise ValueError('Positive finite zeta required')
    # Audit all checkpoints before acquiring any observations.
    schedules = [_schedule(b, x.shape[1], zeta) for b in budgets]
    decisions, logs = [], []
    stream = 0
    for budget, (half, schedule) in zip(budgets, schedules):
        start = time.perf_counter()
        selected = []
        subroutines = []
        local_steps = 0
        for spec in schedule:
            active = targets.copy()
            sub_log = []
            for k in range(1, spec['n'] + 1):
                choices = []
                for d in range(1, spec['max_dimension'] + 1):
                    weights, value, success = contrast_design(x[:, :d], xall[active, :d])
                    if (4**k) * value <= spec['B'] + 1e-8:
                        choices.append((d, weights, value, success))
                if not choices:
                    raise RuntimeError('No feasible model dimension; first-coordinate assumptions may have failed')
                d, weights, value, success = choices[-1]
                counts = _integer_design(x[:, :d], weights, spec['per_round'])
                px, py = [], []
                for index, repetitions in zip(exp, counts):
                    for _ in range(int(repetitions)):
                        reward = float(observe(int(index), stream)); stream += 1; local_steps += 1
                        if not np.isfinite(reward):
                            raise ValueError('Non-finite experiment outcome')
                        px.append(xall[index, :d]); py.append(reward - costs[index])
                        logs.append({'step': local_steps, 'checkpoint': int(budget), 'index': int(index),
                                     'outcome': reward, 'stage': 'selection', 'i': spec['i'],
                                     'j': spec['j'], 'round': k, 'cost': float(costs[index])})
                theta = np.linalg.lstsq(np.asarray(px), np.asarray(py), rcond=None)[0]
                scores = xall[active, :d] @ theta
                best = float(np.max(scores))
                # Strictly follow score difference >= 2^-k; no truth access.
                active = active[(best - scores) < 2.**(-k)]
                if not len(active):
                    raise RuntimeError('GEMS-b removed every candidate')
                sub_log.append({'round': k, 'dimension': d, 'continuous_objective': value,
                                'design_optimizer_converged': success, 'counts': counts.tolist(),
                                'remaining': active.tolist()})
            # Algorithm 3 allows an arbitrary remaining arm. Use catalog order.
            chosen = int(active[0])
            if chosen not in selected:
                selected.append(chosen)
            subroutines.append({**spec, 'candidate': chosen, 'rounds': sub_log})
        if not selected:
            raise RuntimeError('Zhu selection produced no candidate')
        validation_each = half // len(selected)
        if validation_each < 1:
            raise RuntimeError('Zhu validation budget cannot cover the selection set')
        estimates = []
        for index in selected:
            values = []
            for _ in range(validation_each):
                reward = float(observe(index, stream)); stream += 1; local_steps += 1
                if not np.isfinite(reward): raise ValueError('Non-finite validation outcome')
                values.append(reward - costs[index])
                logs.append({'step': local_steps, 'checkpoint': int(budget), 'index': index,
                             'outcome': reward, 'stage': 'validation', 'cost': float(costs[index])})
            estimates.append(float(np.mean(values)))
        if local_steps > budget:
            raise RuntimeError('Zhu budget exceeded')
        decisions.append({'budget': int(budget), 'selected_index': int(selected[int(np.argmax(estimates))]),
                          'queries': local_steps, 'certified': False, 'subroutines': subroutines,
                          'preselected': selected, 'validation_each': validation_each,
                          'validation_net_means': estimates, 'wall_seconds': time.perf_counter()-start,
                          'baseline_source': 'Zhu et al. AISTATS 2022 Algorithms 3-4; approximate numerical design and QR rounding',
                          'certificate_scope': 'No published identification or safety guarantee under these numerical and protocol adaptations'})
    return decisions, logs

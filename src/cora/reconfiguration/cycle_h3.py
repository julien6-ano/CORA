"""Conservative paired H3 score bound for complete two-factor catalogs.

This bound assumes iid (or conditional-mean constant) paired episodes with
individual normalized returns in [0,1]. It does not certify these assumptions
or floating-point arithmetic. The bet and risk must be fixed in advance.
"""
from __future__ import annotations

from itertools import combinations
import math

import numpy as np


def _cycle_count(rows: int, columns: int) -> int:
    return sum(math.comb(rows, k) * math.comb(columns, k) *
               math.factorial(k) * math.factorial(k - 1) // 2
               for k in range(2, min(rows, columns) + 1))


def paired_cycle_h3_upper(states, returns, delta: float, bet: float = .99):
    """Upper bound on the best additive residual using one complete bank.

    ``states`` contains each (row, column) exactly once; ``returns`` has one
    paired observation per state and episode. Risk ``delta`` is for the
    entire scene, all cycles and both signs. The output score bounds
    min_(a,b) max_(i,j) |E[R_ij] - a_i - b_j| with probability >= 1-delta.

    The dual of this minimax problem ranges over alternating cycles of the
    complete bipartite graph. A 2k-cycle normalized to l1 norm one is a sum
    of k-1 normalized rectangles with total coefficients 2(k-1)/k. We bound
    every episode's cycles using all rectangles and this factor. Then a fixed
    bet martingale is inverted for all cycles with a union bound. Numerical
    roundoff and solver/library correctness are not formally certified.
    """
    states = np.asarray(states)
    z = np.asarray(returns, dtype=float)
    if states.ndim != 2 or states.shape[1] != 2 or z.ndim != 2 or z.shape[0] != len(states) or z.shape[1] == 0:
        raise ValueError('Expected paired returns for a nonempty two-factor catalog')
    if not np.isfinite(z).all() or np.any((z < 0) | (z > 1)):
        raise ValueError('Returns must lie in [0,1]')
    if not (np.isfinite(delta) and 0 < delta < 1 and np.isfinite(bet) and 0 < bet < 1):
        raise ValueError('Invalid risk or bet')
    grid = [tuple(row) for row in states.tolist()]
    try:
        rows = sorted({s[0] for s in grid})
        cols = sorted({s[1] for s in grid})
        lookup = {s: i for i, s in enumerate(grid)}
    except (TypeError, ValueError) as e:
        raise ValueError('Invalid factor levels') from e
    if min(len(rows), len(cols)) < 2 or len(lookup) != len(grid) or len(grid) != len(rows)*len(cols):
        raise ValueError('Catalog must be a complete grid with distinct states')
    matrix = z[np.array([[lookup[(i,j)] for j in cols] for i in rows])]
    envelope = np.zeros(z.shape[1])
    for i, j in combinations(range(len(rows)), 2):
        for k, l in combinations(range(len(cols)), 2):
            rectangle = (matrix[i,k] + matrix[j,l] - matrix[i,l] - matrix[j,k]) / 4
            envelope = np.maximum(envelope, np.abs(rectangle))
    max_k = min(len(rows), len(cols))
    envelope = np.minimum(.5, (2 - 2/max_k)*envelope)
    cycle_count = _cycle_count(len(rows), len(cols))
    threshold = math.log(2 * cycle_count / delta)
    lo, hi = 0., 1.
    for _ in range(60):
        mid = (lo + hi) / 2
        if mid == 1.:
            break
        log_bet = np.log((1-bet) + bet*(.5-envelope)/(1-mid)).sum()
        if log_bet > threshold:
            hi = mid
        else:
            lo = mid
    upper = min(.5, max(0., hi - .5) + 1e-10)
    return {'upper': float(upper), 'delta': float(delta), 'bet': float(bet),
            'episodes': int(z.shape[1]), 'cycles': cycle_count,
            'rectangle_factor': 2 - 2/max_k,
            'numerical_tolerance': 1e-10}

"""Fixed-sample simultaneous bounds for paired bounded simulator returns.

Each column must be one independent, identically distributed episode stream;
rows may be dependent because every organization sees the same stream.  These
bounds do not validate model discrepancy bounds or sequential sampling.
"""
from __future__ import annotations

import math
import numpy as np


def paired_intervals(returns, baseline: int, delta: float = 0.05, method: str = "bernstein"):
    """Simultaneous intervals for mean return differences to a given row.

    Returns must have known support [0,1], shape (organizations, episodes).
    The baseline is the row index, not an external organization identifier.
    Hoeffding or two-sided empirical Bernstein (Maurer & Pontil, Thm. 4) and
    a union bound over the non-baseline rows are used.  Clipping to [-1,1]
    uses the known support and preserves coverage.
    """
    x = np.asarray(returns, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        raise ValueError("Need at least two organizations and two episodes")
    if not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError("Returns must be finite and in [0,1]")
    if not isinstance(baseline, (int, np.integer)) or not 0 <= baseline < len(x):
        raise ValueError("Invalid baseline row")
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0,1)")
    mask = np.arange(len(x)) != baseline
    differences = x[mask] - x[baseline]
    n = x.shape[1]
    m = differences.shape[0]
    if method == "hoeffding":
        radius = np.full(m, math.sqrt(2 * math.log(2 * m / delta) / n))
    elif method == "bernstein":
        # Two tails and m contrasts each receive delta/(2m). The theorem's
        # one-tail logarithm is log(2/delta_tail). Variance is unbiased.
        log_term = math.log(4 * m / delta)
        sample_var = differences.var(axis=1, ddof=1)
        radius = np.sqrt(2 * sample_var * log_term / n) + 14 * log_term / (3 * (n - 1))
    else:
        raise ValueError("Unknown method")
    mean = differences.mean(axis=1)
    return {"indices": np.flatnonzero(mask), "mean": mean, "radius": radius,
            "lower": np.maximum(-1., mean - radius),
            "upper": np.minimum(1., mean + radius)}

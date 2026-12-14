"""A priori fixed-design regret bounds, conditional on established inputs.

This calculation does not validate a noise proxy, residual bound, numerical
estimability, or the independence of the design from the decision data.  It
counts decision samples only; calibration and preparation must be accounted
for separately.
"""

import math
import numbers
from decimal import Decimal
from fractions import Fraction

import numpy as np


def fixed_design_sample_budget(weights, amplification, sigma, eta, delta, epsilon):
    """Return a sufficient uniform probe count for a simple-regret target.

    Each row corresponds to one identifiable non-status-quo target and each
    column to a distinct probe. Entries are fixed exact reconstruction weights;
    amplification is the corresponding exact residual mismatch l1 norm. The
    caller must establish the assumptions stated in the module docstring, in
    particular independent sub-Gaussian observations with common proxy
    ``sigma**2`` per probe and all reachable targets represented by a row.

    A ``None`` sample count means that this particular sufficient bound cannot
    reach epsilon; it does not imply impossibility for CORA or other methods.
    """
    a = np.asarray(weights, dtype=float)
    kappa = np.asarray(amplification, dtype=float)
    if a.ndim != 2 or not a.shape[0] or not a.shape[1] or not np.isfinite(a).all():
        raise ValueError("A finite nonempty target-by-probe weight matrix is required")
    if kappa.shape != (a.shape[0],) or not np.isfinite(kappa).all() or np.any(kappa < 0):
        raise ValueError("One finite nonnegative amplification per target is required")
    if any(not isinstance(x, numbers.Real) or not np.isfinite(x) for x in (sigma, eta, delta, epsilon)):
        raise ValueError("Finite scalar bounds, confidence and tolerance are required")
    if sigma < 0 or eta < 0 or not 0 < delta < 1 or epsilon <= 0:
        raise ValueError("Require sigma, eta >= 0, 0 < delta < 1 and epsilon > 0")

    norms = np.linalg.norm(a, axis=1)
    floors = eta * kappa
    margins = epsilon - 2 * floors
    noisy = sigma * norms > 0
    impossible = (margins < 0) | ((margins <= 0) & noisy)
    common = {
        "target_count": int(a.shape[0]),
        "probe_count": int(a.shape[1]),
        "model_error_floor": float(2 * floors.max()),
        "confidence": float(1 - delta),
        "includes_calibration": False,
    }
    if impossible.any():
        return {**common, "samples_per_probe": None, "decision_samples": None}
    required = np.zeros_like(floors)
    required[noisy] = (8 * sigma**2 * norms[noisy]**2 * math.log(2 * len(floors) / delta)
                       / margins[noisy]**2)
    count = max(1, math.ceil(float(required.max())))
    return {**common, "samples_per_probe": count, "decision_samples": count * a.shape[1]}


def gaussian_two_world_lower_bound(sigma, gap, delta):
    """Necessary expected observations for a two-world Gaussian decision.

    The status quo has known value zero. An observable alternative has net
    gain ``+gap`` in one world and ``-gap`` in the other, with independent
    Gaussian observations of known standard deviation ``sigma``. Any method
    that chooses the better option in both worlds with failure probability at
    most ``delta`` must use at least this expected number of observations of
    the alternative in the positive world. The same number is a lower bound
    for an almost-sure cap on *all* observations, even for adaptive methods.

    This applies to epsilon-regret only when epsilon is strictly below gap.
    It is not a lower bound for a single fixed world, a bounded-return noise
    class, or a method given free data distinguishing the worlds.
    """
    values = (sigma, gap, delta)
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real)
           or not np.isfinite(v) for v in values):
        raise ValueError("Finite real parameters are required")
    if sigma <= 0 or gap <= 0 or not 0 < delta < .5:
        raise ValueError("Require positive sigma and gap, and 0 < delta < 1/2")
    binary_kl = (1 - 2 * delta) * (math.log1p(-delta) - math.log(delta))
    result = (sigma / gap) ** 2 * binary_kl / 2
    if not math.isfinite(result):
        raise OverflowError("The lower bound exceeds the floating-point range")
    return result


def bernoulli_two_world_lower_bound(gap, delta):
    """Necessary expected observations for a bounded two-world decision.

    The status quo has known value 1/2. An observable alternative gives iid
    Bernoulli returns with mean ``1/2 + gap`` or ``1/2 - gap``. Both options
    are reachable and have zero deployment cost. Any method that chooses the
    better option in both worlds with failure probability at most ``delta``
    must use at least this expected number of alternative observations in the
    positive world. It also bounds any almost-sure cap on total observations.

    This lower bound applies to epsilon-regret only for epsilon < gap. It is a
    result for a two-world subclass, not a simulator-specific or CORA-specific
    result, and it excludes free prior data that distinguish the worlds.
    """
    values = (gap, delta)
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real)
           or not np.isfinite(v) for v in values):
        raise ValueError("Finite real parameters are required")
    if not 0 < gap < .5 or not 0 < delta < .5:
        raise ValueError("Require 0 < gap < 1/2 and 0 < delta < 1/2")
    binary_kl = (1 - 2 * delta) * (math.log1p(-delta) - math.log(delta))
    observation_kl = 2 * gap * (math.log1p(2 * gap) - math.log1p(-2 * gap))
    if observation_kl == 0:
        raise OverflowError("The lower bound exceeds the floating-point range")
    result = binary_kl / observation_kl
    if not math.isfinite(result):
        raise OverflowError("The lower bound exceeds the floating-point range")
    return result


def bounded_gain_certification_necessary_trials(gain, alpha, favorable_success=1., *,
                                                known_status_quo=False):
    """Necessary trial cap for a positive certificate on an ideal data path.

    Every return lies in [0, 1], costs are zero, and paired observations are
    iid across trials. In the favorable world each pair is exactly (0, gain).
    In a second world with zero mean gain, that same pair occurs with
    probability 1/(1+gain); otherwise the pair is (1, 0). A one-sided lower
    bound valid uniformly on both worlds at error level ``alpha`` must have
    an almost-sure cap at least as large as the result if it is positive on
    the favorable data path with probability at least ``favorable_success``.
    Internal randomization must be independent of the observation process
    within each world, and choices must not anticipate future observations.
    No free auxiliary data may distinguish these worlds.

    With ``known_status_quo=True`` a different, stronger-information witness
    holds the status quo fixed at 1-gain in both worlds. The target return is
    always 1 in the favorable world, and equals 1 with probability 1-gain
    and 0 otherwise in the zero-gain world. The returned count is then a
    lower bound on target observations; status-quo observations are not
    required. Both witnesses permit common randomness within each pair.

    These are *necessary* bounds for the stated success on two special worlds,
    not sufficient sample sizes, impossibility claims for an always-abstaining
    method, or simulator-specific guarantees. In particular, this per-scene
    uniform statement is not a necessary bound for marginal calibration over
    a population of scenes. More informative structural assumptions or
    auxiliary observations may exclude the witness. The same bound applies
    to an adaptive stopping rule with an almost-sure cap, as long as its
    entire transcript on the favorable path obeys the conditions.

    Input numbers are interpreted as their decimal text (or exact fractions).
    Integer probability comparisons make the returned threshold exact for
    those inputs. Computations that would require very large integers are
    refused, not approximated. No deployment is authorized.
    """
    def rational(value, name):
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (numbers.Real, Decimal))):
            raise ValueError(f"{name} must be a finite real number")
        try:
            if not math.isfinite(value):
                raise ValueError(f"{name} must be a finite real number")
            return Fraction(str(value))
        except (OverflowError, ZeroDivisionError) as error:
            raise ValueError(f"{name} must be a finite real number") from error

    g, a, success = (rational(gain, "gain"), rational(alpha, "alpha"),
                     rational(favorable_success, "favorable_success"))
    if not 0 < g <= 1 or not 0 < a < 1 or not 0 <= success <= 1:
        raise ValueError("Require gain in (0,1], alpha in (0,1), and success in [0,1]")
    if not isinstance(known_status_quo, bool):
        raise ValueError("known_status_quo must be boolean")
    if success <= a:
        return 0
    q = 1 - g if known_status_quo else 1 / (1 + g)
    if q == 0:
        return 1
    target = a / success
    # Exact comparisons against alpha/success prevent an off-by-one error at
    # equality boundaries. Refuse unusually large computations explicitly.
    limit = 100_000
    max_bits = 2_000_000

    def enough(n):
        operand_bits = (n * max(q.numerator.bit_length(), q.denominator.bit_length())
                        + max(target.numerator.bit_length(), target.denominator.bit_length()))
        if operand_bits > max_bits:
            raise OverflowError("Exact probability comparison exceeds computational limit")
        return (pow(q.numerator, n) * target.denominator
                <= pow(q.denominator, n) * target.numerator)

    low, high = 0, 1
    while not enough(high):
        low = high
        high = min(2 * high, limit)
        if low == high:
            raise OverflowError("Necessary trial count exceeds computational limit")
    while low + 1 < high:
        middle = (low + high) // 2
        if enough(middle):
            high = middle
        else:
            low = middle
    return high

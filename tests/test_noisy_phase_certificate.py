"""Controlled checks of the sufficient noisy tested-comparison condition.

These are synthetic numerical diagnostics, not simulator evidence or a proof
that the assumptions and floating-point computations hold in deployment.
"""

from itertools import product
import math

import numpy as np
import pytest

from cora.reconfiguration.certificates import certify, reconstruction


FEATURES = np.array([[1., 0., 0.], [1., 1., 0.],
                     [1., 0., 1.], [1., 1., 1.]])
PROBES = np.array([0, 1, 2])
VALUES = np.array([.10, .40, .40, .75])
COSTS = np.array([0., .01, .01, .02])
SIGMA, ETA, DELTA, N = .04, .015, .1, 25
COV = np.eye(3) * SIGMA**2 / N


def test_declared_example_has_interaction_and_sufficient_margin():
    theta = np.array([.0875, .325, .325])
    residual = VALUES - FEATURES @ theta
    assert max(abs(residual)) <= ETA
    assert VALUES[3] - VALUES[1] - VALUES[2] + VALUES[0] == pytest.approx(.05)
    gains = VALUES - VALUES[0] - COSTS
    gap = gains[3] - max(gains[PROBES])
    assert gap == pytest.approx(.34)

    rec = reconstruction(FEATURES, PROBES, COV)
    assert rec['identifiable'].all()
    np.testing.assert_allclose(rec['weights'][3], [-2., 1., 1.], atol=1e-10)
    assert rec['bias_amplification'][3] == pytest.approx(4.)
    scale = math.sqrt(2 * math.log(2 * 3 / DELTA))
    q_target = ETA * rec['bias_amplification'][3] + scale * math.sqrt(rec['variance_proxy'][3])
    q_tested = max(scale * math.sqrt(rec['variance_proxy'][s]) for s in PROBES)
    assert gap > 2 * (q_target + q_tested)
    # This is an upper bound on the sufficient sample threshold; strictness
    # matters because equality would only establish a possible tie.
    threshold = (8 * SIGMA**2 * (math.sqrt(6) + math.sqrt(2))**2
                 * math.log(6 / DELTA) / (gap - 2 * ETA * 4)**2)
    assert N > threshold


def test_simultaneous_event_for_several_possible_sample_means():
    rec = reconstruction(FEATURES, PROBES, COV)
    scale = math.sqrt(2 * math.log(6 / DELTA))
    noise_radii = scale * np.sqrt(rec['variance_proxy'])
    gains = VALUES - VALUES[0] - COSTS
    checked = 0
    # Each value is an attainable mean of 25 independent +/-0.04 noises.
    attainable = np.array([-25, -15, -5, 5, 15, 25]) * SIGMA / N
    for noise in product(attainable, repeat=3):
        noise = np.asarray(noise)
        if np.any(np.abs(rec['weights'] @ noise) > noise_radii + 1e-12):
            continue
        out = certify(FEATURES, PROBES, VALUES[PROBES] + noise, COV, COSTS,
                      structural_bound=ETA, delta=DELTA,
                      design_fixed_before_outcomes=True,
                      assumptions_established=True)
        chosen = out['proposed_index']
        intervals = out['intervals']
        assert chosen == 3 and chosen not in PROBES
        assert intervals[chosen]['lower'] > max(intervals[s]['upper'] for s in PROBES)
        assert gains[chosen] > max(gains[PROBES])
        # Numerical output never authorizes operational deployment.
        assert out['selected_index'] == 0 and not out['adoption_authorized']
        checked += 1
    assert checked > 10


def test_all_support_corners_choose_untested_even_if_coverage_fails():
    # Bounds are affine in the three sample means. Corners therefore attain
    # the minimum of each difference L_11 - U_s on the whole support box.
    assert math.sqrt(2 * math.log(6 / DELTA)) < 2.9
    assert math.sqrt(6) < 2.45 and math.sqrt(2) < 1.415
    assert .36 - .14 - .01 - .06 - 2.9 * SIGMA / 5 * (2.45 + 1.415) > .060
    assert .36 + .36 - 2 * .14 - .02 - .06 - 2.9 * SIGMA / 5 * 2.45 > .303

    gains = VALUES - VALUES[0] - COSTS
    for noise in product((-SIGMA, SIGMA), repeat=3):
        out = certify(FEATURES, PROBES, VALUES[PROBES] + noise, COV, COSTS,
                      structural_bound=ETA, delta=DELTA,
                      design_fixed_before_outcomes=True,
                      assumptions_established=True)
        selected = out['proposed_index']
        assert selected == 3
        assert out['intervals'][selected]['lower'] > max(
            out['intervals'][s]['upper'] for s in PROBES)
    assert gains[3] > max(gains[PROBES])

    # This positive-probability outcome is outside the nominal noise event;
    # a correct selection does not imply simultaneous interval coverage.
    out = certify(FEATURES, PROBES, VALUES[PROBES] + [SIGMA, -SIGMA, -SIGMA],
                  COV, COSTS, structural_bound=ETA, delta=DELTA,
                  design_fixed_before_outcomes=True, assumptions_established=True)
    assert gains[3] > out['intervals'][3]['upper']
    assert not out['adoption_authorized']


def test_violating_the_residual_bound_can_break_the_conditional_conclusion():
    invalid_values = VALUES.copy()
    invalid_values[3] = .10
    out = certify(FEATURES, PROBES, invalid_values[PROBES], COV, COSTS,
                  structural_bound=ETA, delta=DELTA,
                  design_fixed_before_outcomes=True,
                  assumptions_established=False)
    chosen = out['proposed_index']
    actual_gain = invalid_values[chosen] - invalid_values[0] - COSTS[chosen]
    assert chosen == 3 and actual_gain < 0
    assert out['intervals'][chosen]['lower'] > 0
    # Any additive representation needs eta >= |factorial contrast| / 4.
    interaction = invalid_values[3] - invalid_values[1] - invalid_values[2] + invalid_values[0]
    assert abs(interaction) / 4 > ETA
    assert not out['adoption_authorized']

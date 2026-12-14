"""Finite instances and edge cases for the fixed-design regret consequence."""

from itertools import product
import math
from fractions import Fraction

import numpy as np
import pytest

from cora.constrained.features import BlockFeatures
from cora.reconfiguration.certificates import certify, reconstruction
from cora.reconfiguration.sample_complexity import (
    bernoulli_two_world_lower_bound, bounded_gain_certification_necessary_trials,
    fixed_design_sample_budget,
    gaussian_two_world_lower_bound,
)


def test_sufficient_budget_controls_enumerated_conditional_regrets():
    states = tuple(product(range(2), repeat=2))
    x = BlockFeatures((2, 2)).matrix(states)
    probes = np.array([0, 1, 2])
    base = reconstruction(x, probes, np.eye(3))
    assert base["identifiable"].all()
    sigma, eta, delta, epsilon = .3, .02, .05, 1.
    result = fixed_design_sample_budget(base["weights"][1:],
        base["bias_amplification"][1:], sigma, eta, delta, epsilon)
    n = result["samples_per_probe"]
    assert result["decision_samples"] == 3 * n
    assert result["includes_calibration"] is False
    covariance = np.eye(3) * sigma**2 / n
    scale = math.sqrt(2 * math.log(6 / delta))
    q = eta * base["bias_amplification"] + scale * sigma * np.linalg.norm(base["weights"], axis=1) / math.sqrt(n)
    assert 2 * max(q) <= epsilon
    # Enumerate adversarial model residuals and mean-noise signs inside the
    # simultaneous event. This checks the actual selector, including costs.
    costs = np.array([0., .05, .1, .2])
    for theta in ([0., .1, .6], [0., -.2, .5], [0., .7, .2]):
        for signs in product((-1., 1.), repeat=4):
            true_values = x @ theta + eta * np.array(signs)
            gains = true_values - true_values[0] - costs
            for noise_signs in product((-1., 1.), repeat=3):
                noise = np.array(noise_signs) * sigma / math.sqrt(n)
                if np.any(np.abs(base["weights"] @ noise) > q + 1e-12):
                    continue
                out = certify(x, probes, true_values[probes] + noise, covariance,
                    costs, structural_bound=eta, delta=delta,
                    design_fixed_before_outcomes=True, assumptions_established=True)
                chosen = out["proposed_index"]
                assert gains[chosen] >= -1e-10
                assert max(gains) - gains[chosen] <= epsilon + 1e-10


def test_floor_does_not_claim_a_general_impossibility():
    weights = np.array([[1., -1.]])
    result = fixed_design_sample_budget(weights, [4.], 1., .1, .05, .8)
    assert result["model_error_floor"] == pytest.approx(.8)
    assert result["samples_per_probe"] is None
    assert result["decision_samples"] is None
    # With no noise the equality case is attainable by this sufficient bound.
    exact = fixed_design_sample_budget(weights, [4.], 0., .1, .05, .8)
    assert exact["samples_per_probe"] == 1


def test_additive_star_reconstructs_a_larger_full_catalogue():
    states = tuple(product(range(3), repeat=4))
    features = BlockFeatures((3, 3, 3, 3)).matrix(states)
    probes = [i for i, state in enumerate(states) if sum(v != 0 for v in state) <= 1]
    assert len(probes) == 1 + 4 * (3 - 1) == 9
    assert len(states) == 81
    model = reconstruction(features, probes, np.zeros((len(probes), len(probes))))
    assert model["identifiable"].all()
    for theta in (np.arange(features.shape[1]), -np.arange(features.shape[1]) / 3):
        values = features @ theta
        np.testing.assert_allclose(model["weights"] @ values[probes], values - values[0], atol=1e-10)


def test_two_world_lower_bound_is_respected_by_exact_gaussian_testing():
    from scipy.stats import norm

    for sigma in (.2, 1., 3.):
        for gap in (.1, .7):
            for delta in (.01, .05, .2):
                # The sign test is minimax-optimal for the symmetric Gaussian
                # hypotheses; this exact fixed-sample count is not a simulation.
                exact = math.ceil((sigma * norm.ppf(1 - delta) / gap) ** 2)
                assert exact + 1e-12 >= gaussian_two_world_lower_bound(sigma, gap, delta)


@pytest.mark.parametrize("sigma,gap,delta", [
    (0., 1., .05), (-1., 1., .05), (1., 0., .05),
    (1., 1., .5), (1., 1., 0.), (True, 1., .05),
])
def test_two_world_lower_bound_rejects_invalid_parameters(sigma, gap, delta):
    with pytest.raises(ValueError):
        gaussian_two_world_lower_bound(sigma, gap, delta)


def test_bounded_two_world_bound_is_respected_by_exact_binomial_testing():
    from scipy.stats import binom

    for gap in (.1, .2, .4):
        for delta in (.05, .2):
            # The symmetric likelihood-ratio test uses a fair tie-break for
            # equal likelihoods; compute its exact fixed-sample error.
            n = 1
            while True:
                error = binom.cdf((n - 1) // 2, n, .5 + gap)
                if n % 2 == 0:
                    error += .5 * binom.pmf(n // 2, n, .5 + gap)
                if error <= delta:
                    break
                n += 1
            assert n + 1e-12 >= bernoulli_two_world_lower_bound(gap, delta)


def test_bounded_lower_bound_constants_at_regime_boundaries():
    # Check the two elementary KL inequalities used to state an explicit
    # bounded-return asymptotic bound, including both closed endpoints.
    for epsilon in (1 / 8, .1, .01, 1e-4):
        gap = 2 * epsilon
        observation_kl = 2 * gap * (math.log1p(2 * gap) - math.log1p(-2 * gap))
        assert observation_kl <= 16 * gap**2
        for delta in (1 / 4, .1, .01, 1e-6):
            binary_kl = (1 - 2 * delta) * (math.log1p(-delta) - math.log(delta))
            assert binary_kl >= math.log(1 / delta) / 4
            assert bernoulli_two_world_lower_bound(gap, delta) >= math.log(1 / delta) / (256 * epsilon**2)


def test_bounded_lower_bound_for_an_adaptive_stopping_rule():
    # Stop when either outcome has appeared three times. Enumerating all
    # terminal paths independently checks the KL chain rule at a random
    # stopping time, rather than only testing fixed sample sizes.
    for gap in (.05, .2, .25):
        p_plus, p_minus = .5 + gap, .5 - gap
        terminal = []

        def walk(successes, failures, probability_plus, probability_minus):
            if successes == 3 or failures == 3:
                terminal.append((successes, failures, probability_plus, probability_minus))
                return
            walk(successes + 1, failures, probability_plus * p_plus, probability_minus * p_minus)
            walk(successes, failures + 1, probability_plus * (1 - p_plus), probability_minus * (1 - p_minus))

        walk(0, 0, 1., 1.)
        assert sum(row[2] for row in terminal) == pytest.approx(1.)
        expected = sum((s + f) * p for s, f, p, _ in terminal)
        transcript_kl = sum(p * math.log(p / q) for _, _, p, q in terminal)
        observation_kl = 2 * gap * math.log(p_plus / p_minus)
        assert transcript_kl == pytest.approx(expected * observation_kl)
        err_plus = sum(p for s, f, p, _ in terminal if f == 3)
        err_minus = sum(q for s, f, _, q in terminal if s == 3)
        delta = max(err_plus, err_minus)
        assert 0 < delta < .5
        assert expected + 1e-12 >= bernoulli_two_world_lower_bound(gap, delta)


@pytest.mark.parametrize("known_status_quo", [False, True])
def test_gain_certification_two_world_witness_and_exact_threshold(known_status_quo):
    # Verify both the zero-gain witness and the exact boundary of its
    # indistinguishable favorable path. The historical .003 signal is only
    # an illustrative input, not a simulator-specific lower bound.
    g, alpha = Fraction(3, 1000), Fraction(1, 20)
    if known_status_quo:
        # Baseline is exactly known and equal in both worlds.
        baseline, favorable_target = 1 - g, Fraction(1)
        favorable_probability = 1 - g
        assert favorable_target - baseline == g
        assert favorable_probability * (1 - baseline) + g * (0 - baseline) == 0
        expected = 998
    else:
        # Each pair is coupled, but pairs are iid across trials.
        favorable_probability = 1 / (1 + g)
        adverse_probability = 1 - favorable_probability
        assert favorable_probability * g + adverse_probability * (-1) == 0
        expected = 1001
    n = bounded_gain_certification_necessary_trials(g, alpha, known_status_quo=known_status_quo)
    assert n == expected
    assert favorable_probability**n <= alpha
    assert favorable_probability**(n - 1) > alpha


def test_gain_certification_randomization_and_exact_boundary():
    # A randomized rule allowed to certify on only success<=alpha of the
    # favorable paths needs no observations at all.
    assert bounded_gain_certification_necessary_trials(.5, .1, .1) == 0
    # Under a known status quo q=1-g=1/2, equality at alpha must not
    # round up to an extra necessary trial.
    assert bounded_gain_certification_necessary_trials(.5, Fraction(1, 8), known_status_quo=True) == 3
    # With success probability pi=.9, the null-world violation probability
    # is pi*q**n; check the exact crossing, not only a logarithm formula.
    g, alpha, success = Fraction(1, 5), Fraction(1, 20), Fraction(9, 10)
    n = bounded_gain_certification_necessary_trials(g, alpha, success, known_status_quo=True)
    assert success * (1 - g)**n <= alpha
    assert success * (1 - g)**(n - 1) > alpha
    assert bounded_gain_certification_necessary_trials(1, .05, known_status_quo=True) == 1


def test_gain_bound_needs_algorithm_randomness_independent_of_future_data():
    # U has the same uniform distribution in both worlds. In the zero-gain
    # world, however, the favorable draw is deliberately coupled to U and is
    # impossible whenever the randomized rule chooses to certify. The
    # required product pi*q is then invalid despite identical U marginals.
    seeds = set(range(210))
    certify = set(range(63))
    null_favorable = set(range(63, 203))
    assert len(certify) / len(seeds) == .3
    assert Fraction(len(null_favorable), len(seeds)) == Fraction(2, 3)
    assert not certify & null_favorable
    assert bounded_gain_certification_necessary_trials(
        Fraction(1, 2), Fraction(1, 20), Fraction(3, 10)
    ) > 1


@pytest.mark.parametrize("gain,alpha,success,known", [
    (0., .05, 1., False), (1.01, .05, 1., False), (True, .05, 1., False),
    (.1, 0., 1., False), (.1, 1., 1., False), (.1, .05, -1., False),
    (.1, .05, 1.01, False), (.1, .05, 1., 1), (float('nan'), .05, 1., False),
])
def test_gain_certification_rejects_invalid_inputs(gain, alpha, success, known):
    with pytest.raises(ValueError):
        bounded_gain_certification_necessary_trials(gain, alpha, success, known_status_quo=known)


@pytest.mark.parametrize("gap,delta", [
    (0., .05), (-.1, .05), (.5, .05), (.1, 0.), (.1, .5), (True, .05),
])
def test_bounded_two_world_bound_rejects_invalid_parameters(gap, delta):
    with pytest.raises(ValueError):
        bernoulli_two_world_lower_bound(gap, delta)


@pytest.mark.parametrize("weights,kappa,sigma,eta,delta,epsilon", [
    ([[1., 2.]], [1., 2.], 1., 0., .05, 1.),
    ([[float('nan')]], [0.], 1., 0., .05, 1.),
    ([[1.]], [-1.], 1., 0., .05, 1.),
    ([[1.]], [0.], -1., 0., .05, 1.),
    ([[1.]], [0.], 1., 0., 1., 1.),
    ([[1.]], [0.], 1., 0., .05, 0.),
])
def test_invalid_inputs_are_rejected(weights, kappa, sigma, eta, delta, epsilon):
    with pytest.raises(ValueError):
        fixed_design_sample_budget(weights, kappa, sigma, eta, delta, epsilon)

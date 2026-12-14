import numpy as np
import pytest

from cora.reconfiguration.retrospective_analysis import summarize_comparison


def test_paired_comparison_uses_reference_bounds_and_excludes_invalid_oracle():
    means = [[0.0, 0.6, 0.8, 99.0], [0.0, 0.2, 0.1, 99.0]]
    lower = [[0.0, 0.5, 0.7, 98.9], [0.0, 0.1, 0.0, 98.9]]
    upper = [[0.0, 0.7, 0.9, 99.1], [0.0, 0.3, 0.2, 99.1]]
    cost = [[0.0, 0.1, 0.2, 0.0]] * 2
    targets = [[True, True, True, False]] * 2
    result = summarize_comparison(
        means, lower, upper, cost, targets, [1, 0], [2, 0], [0, 0],
        family_size=8, seed=3, repetitions=1000,
    )
    assert result["mean_cora_regret_reference_estimate"] == pytest.approx(0.10)
    assert result["mean_baseline_regret_reference_estimate"] == pytest.approx(0.05)
    assert result["mean_cora_minus_baseline_regret_reference_estimate"] == pytest.approx(0.05)
    assert result["paired_interval"]["mean_bounds"] == pytest.approx([-0.05, 0.15])
    assert result["paired_interval"]["interval_status"] == "insufficient_scenes"
    assert result["methods"]["cora"]["status_quo_count"] == 1


def test_bootstrap_is_reproducible_and_constant_ties_do_not_claim_equivalence():
    means = np.tile([0.0, 0.2], (30, 1))
    costs = np.zeros_like(means)
    targets = np.ones_like(means, dtype=bool)
    choices = np.zeros(30, dtype=int)
    arguments = (means, means, means, costs, targets, choices, choices, choices)
    kw = dict(family_size=6, seed=21, repetitions=1000, alpha_reference=0.)
    first = summarize_comparison(*arguments, **kw)
    assert first == summarize_comparison(*arguments, **kw)
    assert first["paired_interval"]["interval_status"] == "degenerate_empirical_distribution"
    assert first["paired_interval"]["scene_bootstrap_interval"] is None


def test_rejects_non_target_choices_and_nonboolean_targets():
    means = [[0.0, 0.2]]
    with pytest.raises(ValueError, match="deployment targets"):
        summarize_comparison(means, means, means, [[0, 0]], [[True, False]],
                             [1], [0], [0], family_size=1, seed=0, repetitions=1000)
    with pytest.raises(ValueError, match="boolean mask"):
        summarize_comparison(means, means, means, [[0, 0]], [[1, 1]],
                             [0], [0], [0], family_size=1, seed=0, repetitions=1000)

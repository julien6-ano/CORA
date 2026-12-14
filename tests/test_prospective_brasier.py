import numpy as np
import pytest

from cora.reconfiguration.prospective_brasier import fixed_experiments, partition_seeds


def test_random_streams_are_repeatable_and_partitioned():
    counts = {"calibration": 5, "observations": 6, "reference": 8}
    first = partition_seeds(123, "forecast_day", counts)
    assert first == partition_seeds(123, "forecast_day", counts)
    assert len(set(sum(first.values(), []))) == sum(counts.values())
    assert first != partition_seeds(124, "forecast_day", counts)
    assert first != partition_seeds(123, "open_season", counts)
    with pytest.raises(ValueError):
        partition_seeds(123, "forecast_day", {"calibration": 0, "observations": 1, "reference": 1})


def test_fixed_design_increases_rank_before_repeated_rows():
    features = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 0], [1, 0, 1]], dtype=float)
    assert fixed_experiments(features, 0, [0, 1, 2, 3], 3) == [0, 1, 3]
    assert fixed_experiments(features, 0, [0, 1, 2], 3) == [0, 1, 2]
    with pytest.raises(ValueError):
        fixed_experiments(features, 0, [1, 2], 2)

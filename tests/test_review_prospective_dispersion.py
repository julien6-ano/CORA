"""Checks for the independent, recorded-data dispersion reanalysis."""

import importlib.util
import math
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "review_prospective_dispersion",
    Path(__file__).resolve().parents[1] / "scripts/review_prospective_dispersion.py",
)
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def records():
    return [
        {"evaluation": {"domain": domain, "context": context, "access": access,
                        "scene_seed": seed,
                        "C3": {name: {"regret_reference_point": float(seed)}
                               for name in review.METHODS}}}
        for domain, context, _ in review.CONTEXTS
        for access in ("full", "restricted")
        for seed in range(86)
    ]


def test_sample_standard_deviation_is_used():
    rows = review.calculate(records())
    expected = math.sqrt(86 * 87 / 12)
    assert len(rows) == 8
    assert rows[0][2] == [f"{expected:.5f}"] * 5


def test_duplicate_unit_is_rejected():
    data = records()
    data[1]["evaluation"]["scene_seed"] = data[0]["evaluation"]["scene_seed"]
    with pytest.raises(ValueError, match="86 distinct units"):
        review.calculate(data)


def test_nonfinite_regret_is_rejected():
    data = records()
    data[0]["evaluation"]["C3"]["cora"]["regret_reference_point"] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        review.calculate(data)


def paper_table():
    return r"""
\begin{table*}
JaxNav & Isolated & Full & 42.500 & 42.500 & 42.500 & 42.500 & 42.500 \\
JaxNav & Isolated & Restricted & 42.500 & 42.500 & 42.500 & 42.500 & 42.500 \\
JaxNav & Shared & Full & 42.500 & 42.500 & 42.500 & 42.500 & 42.500 \\
JaxNav & Shared & Restricted & 42.500 & 42.500 & 42.500 & 42.500 & 42.500 \\
BRASIER & Forecast day & Full & 42.500 & 42.500 & 42.500 & 42.500 & 42.500 \\
BRASIER & Forecast day & Restricted & 42.500 & 42.500 & 42.500 & 42.500 & 42.500 \\
BRASIER & Open season & Full & 42.500 & 42.500 & 42.500 & 42.500 & 42.500 \\
BRASIER & Open season & Restricted & 42.500 & 42.500 & 42.500 & 42.500 & 42.500 \\
\label{tab:prospective}
\end{table*}
"""


def test_paper_means_check_detects_a_changed_result():
    data = records()
    assert review.check_paper_means(data, paper_table()) == 8
    data[0]["evaluation"]["C3"]["cora"]["regret_reference_point"] = 1.0
    with pytest.raises(ValueError, match="Mean mismatch"):
        review.check_paper_means(data, paper_table())


def test_paper_means_check_rejects_unpaired_scenes():
    data = records()
    data[86]["evaluation"]["scene_seed"] = 1000
    with pytest.raises(ValueError, match="different scenes"):
        review.check_paper_means(data, paper_table())

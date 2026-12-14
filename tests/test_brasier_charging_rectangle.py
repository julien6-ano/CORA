import math
import numpy as np
import pytest
from run_brasier_charging_rectangle import interval


def test_bernstein_uses_four_term_support_and_family_probability():
    values = np.full(256, .25)
    d = .05 / 8
    result = interval(values, d)
    expected = 7 * 4 * math.log(4 / d) / (3 * 255)
    assert result['radius_unclipped'] == pytest.approx(expected)
    assert result['lower'] == pytest.approx(.25 - expected)
    assert result['classification'] == 'positive'


def test_reject_out_of_support_and_keep_indeterminate():
    assert interval(np.zeros(256), .05 / 8)['classification'] == 'indeterminate'
    with pytest.raises(ValueError):
        interval(np.array([-2.01, 0.]), .01)

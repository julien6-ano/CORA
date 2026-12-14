from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest


spec = spec_from_file_location('paired_control', Path(__file__).resolve().parents[1] / 'scripts/validate_paired_h3_controlled.py')
module = module_from_spec(spec)
spec.loader.exec_module(module)


def test_synthetic_validation_is_repeatable_and_checks_known_scores():
    a = module.build(7, ncal=25, ntest=7, episodes=32)
    assert a == module.build(7, ncal=25, ntest=7, episodes=32)
    assert all(v['calibration_scores_covered'] == 25 for v in a['results'].values())
    assert all(0 <= v['heldout_h3_covered'] <= 7 for v in a['results'].values())
    with pytest.raises(ValueError):
        module.build(7, ncal=24, ntest=7, episodes=32)

import numpy as np

from cora.reconfiguration.prospective_controlled import controlled_scene, run_controlled


def test_controlled_bound_and_exact_reference():
    valid = controlled_scene(61231, "valid")
    stress = controlled_scene(61231, "stress")
    assert max(map(abs, valid["metadata"]["actual_residual"])) <= valid["structural_bound"]
    assert stress["metadata"]["actual_max_residual"] > stress["structural_bound"]
    x = np.asarray(valid["features"])
    expected = x @ np.asarray(valid["metadata"]["beta"]) + valid["metadata"]["actual_residual"]
    assert np.allclose(expected, valid["reference_means"])


def test_controlled_outputs_include_both_conditions_and_fixed_design():
    result = run_controlled(2, 981000)
    assert len(result) == 4
    assert {row["evaluation"]["context"] for row in result} == {"valid", "stress"}
    assert all(row["evaluation"]["reference_role"] for row in result)

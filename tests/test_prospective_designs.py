from copy import deepcopy
import numpy as np
import pytest
from cora.reconfiguration.prospective import compare_design_information
from cora.reconfiguration.prospective_designs import brasier_designs, jaxnav_designs


def sample(n, domain):
    return {"format":"cora-prospective-scene-v1", "domain":domain, "context":"test", "scene_seed":1,
            "states":[[i] for i in range(n)], "features":np.eye(n).tolist(), "baseline":0,
            "accessible":list(range(n)), "targets":list(range(n)), "costs":[0]*n,
            "experiments":list(range(n)), "means":[0.5]*n, "radii":[0.0]*n,
            "structural_bound":0.0, "reference_means":[999]*n,
            "assumptions":{f"H{i}":"assumed" for i in range(1,6)},
            "seeds":{"development":[],"calibration":[],"observations":[],"reference":[]},
            "metadata":{"access":"full", "delta_observation":0.05, "reference_radii":[1]*n}}


def test_jaxnav_deterministic_equal_budget_and_reference_elision():
    eight = sample(8, "jaxnav"); eight["assumptions"]["H4"] = "deterministic fixed scene"; four = deepcopy(eight)
    four["experiments"] = four["experiments"][:4]; four["means"] = four["means"][:4]; four["radii"] = four["radii"][:4]
    addition, repetition = jaxnav_designs(four, eight)
    assert addition["reference_means"] is repetition["reference_means"] is None
    assert "reference_radii" not in addition["metadata"]
    assert addition["metadata"]["observation_counts"] == [1]*8
    assert repetition["metadata"]["observation_counts"] == [2]*4
    comparison = compare_design_information(addition, repetition)
    assert comparison["addition"]["identifiable_fraction"] == 1
    assert comparison["repetition"]["identifiable_fraction"] == .5
    four["means"][1] = .7
    with pytest.raises(ValueError, match="identical"):
        jaxnav_designs(four, eight)


def test_brasier_uses_only_observation_bank_and_hoeffding_by_counts():
    public = sample(11, "brasier")
    values = np.arange(88).reshape(11,8)/100
    raw = {"observations_indices":np.arange(11), "observations_normalized_return":values,
           "reference_normalized_return":np.full((11,8), 500)}
    addition, repetition = brasier_designs(public, raw)
    assert addition["reference_means"] is repetition["reference_means"] is None
    assert addition["metadata"]["budget"] == repetition["metadata"]["budget"] == 44
    assert repetition["metadata"]["observation_counts"] == [8,8,7,7,7,7]
    assert np.isclose(addition["means"][0], np.mean(values[0,:4]))
    assert np.isclose(repetition["means"][2], np.mean(values[2,:7]))
    assert np.isclose(addition["radii"][0], np.sqrt(np.log(2*11/.05)/(2*4)))
    assert np.isclose(repetition["radii"][2], np.sqrt(np.log(2*6/.05)/(2*7)))
    comparison = compare_design_information(addition, repetition)
    assert comparison["addition"]["identifiable_fraction"] == 1
    assert comparison["repetition"]["identifiable_fraction"] == 6/11
    raw["reference_normalized_return"][:] = -999
    assert brasier_designs(public, raw) == (addition, repetition)
    with pytest.raises(ValueError, match="Observation bank"):
        brasier_designs(public, {**raw, "observations_normalized_return":values[:,:7]})

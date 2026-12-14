import copy

import numpy as np
import pytest

from cora.reconfiguration.prospective import aggregate, analyze_scene, compare_design_information, validate_scene


def scene():
    return {"format": "cora-prospective-scene-v1", "domain": "analytic", "context": "test", "scene_seed": 41,
        "states": [[0, 0], [1, 0], [0, 1], [1, 1]],
        "features": [[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]],
        "baseline": 0, "accessible": [0, 1, 2], "targets": [0, 1, 2, 3], "costs": [0, 0.1, 0.1, 0.2],
        "experiments": [0, 1, 2], "means": [0, 1, 2], "radii": [0, 0, 0], "structural_bound": 0,
        "reference_means": [0, 1, 2, 3],
        "assumptions": {f"H{i}": "controlled" for i in range(1, 6)},
        "seeds": {"development": [1], "calibration": [2], "observations": [3], "reference": [4]},
        "metadata": {"reference_radii": [0, 0, 0, 0], "access": "restricted", "observation_counts": [1, 1, 1]}}


def test_exact_untested_composition_and_no_reference_leak():
    a = scene()
    r = analyze_scene(a)
    assert r["selection"]["methods"]["cora"] == 3
    assert r["selection"]["methods"]["best_observed"] == 2
    assert r["evaluation"]["C2"]["simultaneous_coverage_class"] == "covered"
    assert r["evaluation"]["C3"]["cora"]["regret_reference_point"] == 0
    b = copy.deepcopy(a)
    b["reference_means"] = [10, -5, -10, -20]
    other = analyze_scene(b)
    assert other["selection"] == r["selection"]
    assert other["evaluation"]["C3"]["cora"]["regret_reference_point"] != 0


def test_direct_best_observed_uses_uncertainty_and_inaccessible_excluded():
    a = scene()
    a["radii"] = [0.2, 0.2, 10.0]
    r = analyze_scene(a)
    assert r["selection"]["methods"]["best_observed"] == 1
    assert r["selection"]["methods"]["best_observed_mean"] == 2
    assert r["selection"]["methods"]["best_observed_mean"] in a["experiments"]
    assert r["selection"]["methods"]["point_estimate"] in a["targets"]
    a["accessible"] = [0, 1]
    with pytest.raises(ValueError, match="accessible"):
        validate_scene(a)


def test_best_observed_mean_uses_shared_observations_costs_and_status_quo():
    a = scene()
    a["means"] = [0., .05, .05]
    assert analyze_scene(a)["selection"]["methods"]["best_observed_mean"] == 0
    a["means"] = [0., .5, .5]
    a["costs"][1] = .4
    a["costs"][2] = .1
    assert analyze_scene(a)["selection"]["methods"]["best_observed_mean"] == 2
    b = copy.deepcopy(a)
    b["reference_means"] = [0., 0., -999., 9999.]
    assert analyze_scene(a)["selection"] == analyze_scene(b)["selection"]


def test_no_reference_and_no_false_exact_coverage():
    a = scene()
    a["metadata"].pop("reference_radii")
    assert analyze_scene(a)["evaluation"]["C2"]["simultaneous_coverage_class"] == "unavailable"
    a["reference_means"] = None
    assert analyze_scene(a)["evaluation"]["C3"] == {}


def test_seed_leak_and_inconsistent_model_fail_closed():
    a = scene()
    a["seeds"]["reference"] = [3]
    with pytest.raises(ValueError, match="overlap"):
        validate_scene(a)
    a = scene()
    a["accessible"] = [0, 1, 2, 3]
    a["experiments"] = [0, 1, 2, 3]
    a["means"] = [0, 1, 2, 50]
    a["radii"] = [0, 0, 0, 0]
    result = analyze_scene(a)["selection"]
    assert result["model_status"] == "inconsistent_model"
    assert result["methods"]["cora"] == 0
    assert not result["adoption_authorized"]


def test_scene_aggregation_and_access_strata():
    a = scene(); b = copy.deepcopy(a); b["scene_seed"] = 42
    c = copy.deepcopy(a); c["metadata"]["access"] = "full"
    summary = aggregate([analyze_scene(x) for x in (a, b, c)], bootstrap_repetitions=100)
    assert sorted(g["scene_count"] for g in summary["groups"]) == [1, 2]
    group = next(g for g in summary["groups"] if g["scene_count"] == 2)
    assert group["comparisons"]["best_observed"]["scene_bootstrap_95_percent"] is None
    assert group["comparisons"]["best_observed"]["interval_status"] == "insufficient_scenes"
    with pytest.raises(ValueError, match="Duplicate"):
        aggregate([analyze_scene(a), analyze_scene(a)], bootstrap_repetitions=100)


def test_aggregate_constant_and_varying_paired_samples():
    base = analyze_scene(scene())
    samples = []
    for seed in range(20):
        item = copy.deepcopy(base)
        item["evaluation"]["scene_seed"] = seed
        samples.append(item)
    paired = aggregate(samples, bootstrap_repetitions=100)["groups"][0]["comparisons"]["best_observed"]
    assert paired["scene_bootstrap_95_percent"] is None
    assert paired["interval_status"] == "degenerate_empirical_distribution"
    samples[-1]["evaluation"]["C3"]["cora"]["regret_reference_point"] += .1
    paired = aggregate(samples, bootstrap_repetitions=100)["groups"][0]["comparisons"]["best_observed"]
    assert paired["interval_status"] == "computed"
    assert paired["scene_bootstrap_95_percent"] is not None


def test_equal_budget_addition_vs_repetition_identifiability():
    a = scene()
    b = copy.deepcopy(a)
    b["experiments"] = [0, 1]; b["means"] = [0, 1]; b["radii"] = [0, 0]
    b["metadata"]["observation_counts"] = [1, 2]
    comparison = compare_design_information(a, b)
    assert comparison["addition"]["identifiable_fraction"] == 1
    assert comparison["repetition"]["identifiable_fraction"] == .5
    b["metadata"]["observation_counts"] = [1, 1]
    with pytest.raises(ValueError, match="same total"):
        compare_design_information(a, b)


def test_equal_budget_width_difference_uses_common_nonbaseline_targets_only():
    addition = scene()
    addition["radii"] = [.1, .1, .1]
    repetition = copy.deepcopy(addition)
    repetition["experiments"] = [0, 1]
    repetition["means"] = [0, 1]
    repetition["radii"] = [.2, .2]
    repetition["metadata"]["observation_counts"] = [1, 2]
    result = compare_design_information(addition, repetition)
    assert result["common_finite_nonbaseline_target_count"] == 1
    assert result["mean_width_difference_common_finite_nonbaseline"] == pytest.approx(-.4)
    repetition["experiments"] = [0]
    repetition["means"] = [0]
    repetition["radii"] = [.2]
    repetition["metadata"]["observation_counts"] = [3]
    result = compare_design_information(addition, repetition)
    assert result["common_finite_nonbaseline_target_count"] == 0
    assert result["mean_width_difference_common_finite_nonbaseline"] is None

import copy

import pytest

from cora.reconfiguration.prospective_report import report


def row(seed, *, domain="jaxnav", access="restricted", delta=0.0, reference=True):
    methods = {}
    if reference:
        for name, regret in (("cora", 1 + delta), ("status_quo", 2),
                             ("best_observed", 1.5), ("point_estimate", .8)):
            methods[name] = {"regret_reference_point": regret, "gain_reference_point": -regret,
                             "abstained": name == "status_quo", "selected_untested": name == "cora",
                             "harmful_reference_point": True,
                             "harmful_reference_class": "uncertain"}
    c2 = {"model_status": "compatible"}
    if reference:
        c2.update(point_simultaneous_coverage_finite=True, simultaneous_coverage_class="uncertain")
    return {"format": "cora-prospective-result-v1", "domain": domain, "context": "shared",
            "access": access, "prefix": 8, "budget": 32, "scene_seed": seed,
            "C1": {"identifiable_fraction": .8, "finite_fraction": .8, "mean_finite_width": 2.0,
                   "mean_untested_finite_width": None, "mean_untested_bias_amplification": None},
            "C2": c2, "C3": methods, "assumptions": {f"H{i}": "assumed" for i in range(1, 6)}}


def test_planned_paired_family_keeps_missing_comparison_and_uses_scenes():
    rows = [row(1, delta=.2), row(2, delta=-.2), row(3, reference=False)]
    common = {"domain": "jaxnav", "context": "shared", "access": "restricted", "prefix": 8, "budget": 32}
    family = [{**common, "comparator": "best_observed"},
              {**common, "domain": "brasier", "comparator": "best_observed"}]
    result = report([{"evaluation": r} for r in rows], family=family, bootstrap_repetitions=200)
    assert result["family_size"] == 2
    c = result["paired_regret_differences_cora_minus_comparator"]
    assert c[0]["n"] == 2
    assert c[0]["mean"] == pytest.approx(-.5)
    assert c[0]["bonferroni_scene_bootstrap_interval"] is None
    assert c[0]["missing_reference_scenes"] == 1
    assert c[1]["n"] == 0 and c[1]["bonferroni_scene_bootstrap_interval"] is None
    summary = result["groups"][0]
    assert summary["C2"]["point_simultaneous_coverage_finite"]["n"] == 2
    assert summary["C2"]["point_coverage_missing_scenes"] == 1
    assert summary["C2"]["simultaneous_coverage_class_counts"]["uncertain"] == 2
    assert summary["C2"]["simultaneous_coverage_class_counts"]["unavailable"] == 1
    assert summary["C3"]["cora"]["harmful_reference_class_counts"]["uncertain"] == 2
    assert summary["C1"]["mean_untested_finite_width"]["mean"] is None
    assert any("not propagated" in text for text in result["limitations"])
    assert any("does not establish equivalence" in text for text in result["limitations"])


def test_grouping_order_invariance_and_wilson_not_zero_width():
    rows = [row(1), row(2, delta=.3), row(1, domain="brasier"), row(1, access="full")]
    first = report(rows, bootstrap_repetitions=150)
    second = report(list(reversed(rows)), bootstrap_repetitions=150)
    assert first == second
    assert first["family_status"] == "exploratory_observed_groups"
    assert first["family_size"] == 9
    group = next(g for g in first["groups"] if g["scene_count"] == 2)
    rate = group["C3"]["cora"]["selected_untested"]
    assert rate["fraction"] == 1 and rate["wilson_95_percent"][0] < 1


def test_reject_duplicate_scene_aggregate_and_invalid_family():
    r = row(1)
    with pytest.raises(ValueError, match="Duplicate scene"):
        report([r, copy.deepcopy(r)], bootstrap_repetitions=100)
    with pytest.raises(ValueError, match="Detailed scene"):
        report({"groups": []}, bootstrap_repetitions=100)
    with pytest.raises(ValueError, match="Each family entry"):
        report([r], family=[{"comparator": "best_observed"}], bootstrap_repetitions=100)
    with pytest.raises(ValueError, match="100"):
        report([r], bootstrap_repetitions=99)


def test_optional_mean_comparator_is_secondary_and_primary_family_unchanged():
    a, b = row(1), row(2)
    for r in (a, b):
        r["C3"]["best_observed_mean"] = dict(r["C3"]["best_observed"])
    family = [{"domain": "jaxnav", "context": "shared", "access": "restricted", "prefix": 8,
               "budget": 32, "comparator": "best_observed"}]
    result = report([a, b], family=family, bootstrap_repetitions=100)
    assert result["family_size"] == 1
    assert result["paired_regret_differences_cora_minus_comparator"][0]["comparator"] == "best_observed"
    secondary = result["secondary_paired_regret_differences_cora_minus_best_observed_mean"]
    assert len(secondary) == 1 and secondary[0]["comparator"] == "best_observed_mean"
    assert secondary[0]["n"] == 2 and secondary[0]["mean"] == pytest.approx(-.5)
    assert secondary[0]["unadjusted_scene_bootstrap_95_percent"] is None
    old = report([row(1)], family=family, bootstrap_repetitions=100)
    assert old["secondary_paired_regret_differences_cora_minus_best_observed_mean"] == []
    assert "best_observed_mean" not in old["groups"][0]["C3"]


def test_equal_budget_design_contrasts_and_large_scene_interval():
    rows = []
    for seed in range(20):
        comparison = {"addition": {"budget": 32, "identifiable_fraction": .8, "mean_finite_width": 2.},
                      "repetition": {"budget": 32, "identifiable_fraction": .5, "mean_finite_width": 3.},
                      "common_finite_nonbaseline_target_count": 4,
                      "mean_width_difference_common_finite_nonbaseline": -.25}
        rows.append({"evaluation": row(seed, delta=seed/100), "design_comparison": comparison})
    summary = report(rows, bootstrap_repetitions=100)
    c1 = summary["groups"][0]["C1"]["addition_minus_repetition_same_budget"]
    assert c1["identifiable_fraction"]["mean"] == pytest.approx(.3)
    assert c1["mean_finite_width"]["mean"] == -1
    assert c1["mean_width_difference_common_finite_nonbaseline"]["mean"] == -.25
    assert c1["common_finite_nonbaseline_target_count"]["mean"] == 4
    assert c1["common_finite_nonbaseline_target_count"]["n"] == 20
    assert any("different target sets" in text for text in summary["limitations"])
    assert summary["paired_regret_differences_cora_minus_comparator"][0]["bonferroni_scene_bootstrap_interval"] is not None
    rows[0]["design_comparison"]["repetition"]["budget"] = 31
    with pytest.raises(ValueError, match="equal observation budgets"):
        report(rows, bootstrap_repetitions=100)


def test_constant_paired_differences_do_not_produce_spurious_zero_width_interval():
    rows = [row(i) for i in range(25)]
    result = report(rows, bootstrap_repetitions=100)
    comparison = next(x for x in result["paired_regret_differences_cora_minus_comparator"]
                      if x["comparator"] == "best_observed")
    assert comparison["mean"] == -.5
    assert comparison["interval_status"] == "degenerate_empirical_distribution"
    assert comparison["bonferroni_scene_bootstrap_interval"] is None

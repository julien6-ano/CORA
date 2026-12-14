"""R3 fixtures: fixed public designs, numerical references and portable traces."""
import importlib.util
import inspect
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from cora.reconfiguration.characterization_study import make_support
from cora.reconfiguration.precision_augmentation_study import (
    METHODS, apply_plan, balanced_counts, choose_additions, evaluate_private,
    exact_precision_reference, make_plan, public_plans)

ROOT = Path(__file__).resolve().parents[1]


def cli():
    scripts = str(ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    spec = importlib.util.spec_from_file_location(
        "precision_augmentation_cli", ROOT / "scripts/run_icaps_precision_augmentation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("size,budget", [(11, 128), (12, 256), (15, 1024)])
def test_balanced_counts_spend_the_exact_budget_with_declared_ties(size, budget):
    counts = balanced_counts(np.arange(size), budget)
    assert counts.sum() == budget and counts.max()-counts.min() <= 1
    assert np.all(counts[:budget % size] == budget//size+1)
    with pytest.raises(ValueError):
        balanced_counts(np.array([2, 0]), budget)


@pytest.mark.parametrize("support,kappa", [("path_3", 4), ("path_5", 6), ("path_7", 8)])
def test_repetition_cannot_reduce_the_known_structural_floor(support, kappa):
    a = make_plan(support, "repeat", 0, 128, 0.)
    b = make_plan(support, "repeat", 4, 1024, 0.)
    assert a["target_amplification"] == pytest.approx(kappa)
    assert b["target_amplification"] == pytest.approx(kappa)
    assert a["target_radius"] == pytest.approx(.2*kappa)
    assert b["actual_additions"] == 0 and b["logical_queries"] == 1024


def test_rank_and_precision_can_coincide_and_are_not_forced_apart():
    rank = make_plan("path_7", "rank_greedy", 1, 256, .05)
    precision = make_plan("path_7", "precision_greedy", 1, 256, .05)
    assert rank["added"] == precision["added"] == [1]
    assert precision["rank_initial"] == precision["rank_final"] == 11
    assert precision["target_amplification"] == pytest.approx(4.)
    assert .8 < precision["target_radius"] < 1.1
    # Noiseless floor .8 makes requested precision .7 impossible.
    assert precision["target_radius"] > .7


def test_rank_restoration_and_precision_are_distinct_even_when_radius_is_finite():
    unavailable = make_plan("disconnected", "repeat", 0, 256, 0.)
    restored = make_plan("disconnected", "rank_greedy", 1, 256, 0.)
    assert unavailable["target_radius"] is None
    assert unavailable["rank_final"] == 10
    assert restored["rank_final"] == 11
    assert restored["target_identifiable"] and restored["target_radius"] > .7
    assert restored["target"] not in restored["experimental_candidates"]
    assert restored["target"] not in restored["experiment_order"]


def test_noise_overhead_can_make_an_unnecessary_addition_worse():
    repeat = make_plan("path_3", "repeat", 0, 256, .05)
    extra = make_plan("path_3", "precision_greedy", 1, 256, .05)
    assert repeat["target_amplification"] == pytest.approx(extra["target_amplification"])
    assert repeat["logical_queries"] == extra["logical_queries"] == 256
    assert extra["target_radius"] > repeat["target_radius"]


def test_public_functions_do_not_accept_hidden_returns_or_outcomes():
    forbidden = {"truth", "reference_values", "theta", "residual", "means", "outcomes"}
    for function in (choose_additions, make_plan, public_plans, exact_precision_reference):
        assert not forbidden & set(inspect.signature(function).parameters)
    assert set(inspect.signature(apply_plan).parameters) == {
        "plan", "means", "assumptions_established"}


def test_applying_fixed_weights_changes_centers_but_cannot_change_precision():
    plan = make_plan("path_5", "precision_greedy", 1, 256, .05)
    before = json.dumps(plan, sort_keys=True)
    zero = apply_plan(plan, np.zeros(len(plan["counts"])), assumptions_established=True)
    changed = apply_plan(plan, np.arange(len(plan["counts"])), assumptions_established=False)
    assert before == json.dumps(plan, sort_keys=True)
    assert [r["radius"] for r in zero["intervals"]] == [r["radius"] for r in changed["intervals"]]
    assert changed["authorized_index"] == plan["baseline"]
    assert not changed["adoption_authorized"]
    with pytest.raises(ValueError, match="finite mean"):
        apply_plan(plan, [np.nan]*len(plan["counts"]), assumptions_established=True)


def test_positive_numerical_proposal_never_authorizes_real_deployment():
    plan = make_plan("path_5", "precision_greedy", 1, 256, .05)
    # Neither a caller-supplied assumption nor a forged public-plan flag
    # establishes exact arithmetic. Retain the proposal for study metrics.
    plan["formal_arithmetic_verified"] = True
    means = np.arange(len(plan["counts"]), dtype=float)
    conditional = apply_plan(plan, means, assumptions_established=True)
    unsupported = apply_plan(plan, means, assumptions_established=False)
    assert conditional["proposed_index"] != plan["baseline"]
    assert conditional["proposed_index"] == unsupported["proposed_index"]
    assert conditional["conditional_simulation_index"] == conditional["proposed_index"]
    assert unsupported["conditional_simulation_index"] == plan["baseline"]
    for result in (conditional, unsupported):
        assert result["authorized_index"] == plan["baseline"]
        assert result["adoption_authorized"] is False
        assert result["formal_arithmetic_verified"] is False
    metrics = evaluate_private(plan, conditional, np.zeros(36), [1.1])
    assert metrics["proposed_index"] == conditional["proposed_index"]
    assert metrics["conditional_simulation_index"] == conditional["proposed_index"]
    assert metrics["authorized_index"] == plan["baseline"]
    assert metrics["proposal_regret"] == pytest.approx(
        plan["deployment_costs"][conditional["proposed_index"]])
    legacy = {key: value for key, value in conditional.items() if key not in
              {"conditional_simulation_index", "adoption_authorized", "formal_arithmetic_verified"}}
    legacy["authorized_index"] = conditional["proposed_index"]
    replayed = evaluate_private(plan, legacy, np.zeros(36), [1.1])
    assert replayed["conditional_simulation_index"] == conditional["proposed_index"]
    assert replayed["authorized_index"] == plan["baseline"]
    assert replayed["adoption_authorized"] is False
    with pytest.raises(ValueError, match="explicit boolean"):
        apply_plan(plan, means, assumptions_established="true")


def test_precision_verifier_distinguishes_legacy_simulation_from_real_authority():
    spec = importlib.util.spec_from_file_location('precision_verifier',
        ROOT / 'scripts/verify_icaps_precision_augmentation.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    assert module.verify_authorization_metrics({'authorized_index': 3}, 3, 0, True) == 'legacy_conditional_simulation_only'
    current = {'authorized_index': 0, 'conditional_simulation_index': 3,
               'adoption_authorized': False, 'formal_arithmetic_verified': False}
    assert module.verify_authorization_metrics(current, 3, 0, True) == 'fail_closed_numerical_proposal'
    with pytest.raises(AssertionError):
        module.verify_authorization_metrics({**current, 'authorized_index': 3}, 3, 0, True)
    with pytest.raises(AssertionError):
        module.verify_authorization_metrics({**current, 'adoption_authorized': True}, 3, 0, True)


def test_finite_precise_contrast_need_not_authorize_a_positive_gain():
    plan = make_plan("path_7", "precision_greedy", 1, 256, 0.)
    result = apply_plan(plan, np.zeros(len(plan["counts"])), assumptions_established=True)
    evaluated = evaluate_private(plan, result, np.zeros(36), [.7, 1.1, 1.5])
    assert evaluated["precision_attained"] == {"0.7": False, "1.1": True, "1.5": True}
    assert not evaluated["target_positive_lower"]
    assert evaluated["proposal_abstained"] and not result["adoption_authorized"]
    assert evaluated["logical_queries"] == 256


def test_nonidentifiable_target_is_retained_in_coverage_denominators():
    plan = make_plan("disconnected", "repeat", 0, 256, 0.)
    result = apply_plan(plan, np.zeros(len(plan["counts"])), assumptions_established=True)
    metrics = evaluate_private(plan, result, np.zeros(36), [1.1])
    assert not metrics["target_identifiable"]
    assert metrics["target_interval_covered"] is None
    assert metrics["finite_target_count"] == metrics["unsupported_target_count"] == 18
    assert metrics["coverage_all_targets"] == .5
    assert not metrics["precision_attained"]["1.1"]


def test_exact_small_reference_matches_independent_graph_distances_and_is_capped():
    result = exact_precision_reference(budget=256, sigma=0.)
    assert result["status"] == "complete" and result["configurations_explored"] == 8
    for row in result["rows"]:
        adjacency = {i: [] for i in range(6)}
        for index in row["pool"]:
            left, right = result["states"][index]
            adjacency[left].append(3+right)
            adjacency[3+right].append(left)
        todo, seen, distance = [(1, 0)], {1}, None
        for node, depth in todo:
            if node == 4:
                distance = depth; break
            for neighbour in adjacency[node]:
                if neighbour not in seen:
                    seen.add(neighbour); todo.append((neighbour, depth+1))
        assert row["identifiable"] == (distance is not None)
        if distance is not None:
            assert row["radius"] == pytest.approx(.2*(distance+1))
    assert result["optima_by_added_budget"][1]["minimum_radius"] == pytest.approx(.8)
    capped = exact_precision_reference(budget=256, sigma=0., max_configurations=2)
    assert capped["status"] == "unresolved" and "optima_by_added_budget" not in capped


def tiny_protocol():
    cfg = json.loads((ROOT / "configs/icaps_precision_augmentation_v1.json").read_text())
    cfg.update(supports=["path_7"], budgets=[32], primary_budget=32,
               addition_counts=[0, 1], noise_proxy_std=[.05],
               residuals=["additive", "misspecified"])
    cfg["analysis"]["bootstrap_resamples"] = 10
    cfg["seed_ranges"] = {"development": [2147483700, 2147483700],
                          "pilot": [2147483701, 2147483701],
                          "assessment": [2147483702, 2147483702]}
    return cfg


def test_assessment_requires_frozen_fingerprint_after_review(tmp_path):
    module, cfg = cli(), tiny_protocol()
    config = tmp_path / "fixture.json"
    config.write_text(json.dumps(cfg))
    out = tmp_path / "assessment"
    with pytest.raises(ValueError, match="Prepare and review"):
        module.run(out, cfg, "assessment", config_path=config)
    assert not out.exists()
    frozen = module.prepare(out, cfg, "assessment", config)
    with pytest.raises(ValueError, match="post-review"):
        module.run(out, cfg, "assessment", config_path=config,
                   controlled_authorized=True, approved_fingerprint="wrong")
    assert list(module.load_units(out)) == []
    module.require_assessment_approval(out, frozen, True, frozen["fingerprint"])


def test_trace_resume_integrity_reconstruction_and_shared_noise(tmp_path, monkeypatch):
    module, cfg = cli(), tiny_protocol()
    config = tmp_path / "fixture.json"
    config.write_text(json.dumps(cfg))
    out = tmp_path / "run"
    module.run(out, cfg, "pilot", config_path=config, max_units=0)
    assert list(module.load_units(out)) == []
    module.run(out, cfg, "pilot", config_path=config, max_units=1)
    before = list(module.load_units(out))
    assert len(before) == 1 and len(before[0]["records"]) == 10
    module.run(out, cfg, "pilot", config_path=config)
    assert before == list(module.load_units(out))
    plans = json.loads((out / "public_plans.json").read_text())
    for record in before[0]["records"]:
        plan = plans["plans"][record["plan_key"]]
        assert sum(plan["counts"]) == 32 and plan["target"] not in plan["experiment_order"]
        if record["residual"] == "misspecified":
            assert record["metrics"]["authorized_index"] == 0
    monkeypatch.setattr(module, "public_plans", lambda *a, **k: pytest.fail("No planning during rebuild"))
    monkeypatch.setattr(module, "apply_plan", lambda *a, **k: pytest.fail("No new fit during rebuild"))
    report = module.analyse(out)
    assert report["included_worlds"] == 1
    assert all(row["confidence_interval"] is None
               for row in report["deterministic_plan_metrics"].values())
    # Portability: a new local path does not alter the server provenance.
    imported = tmp_path / "different-local-path"
    import shutil
    shutil.copytree(out, imported)
    assert module.analyse(imported) == report
    folder = out / "units" / f"world_{before[0]['seed']}"
    marker = json.loads((folder / "COMPLETED.json").read_text())
    (folder / marker["result"]).write_text("{}")
    with pytest.raises(ValueError, match="Corrupt"):
        module.analyse(out)


def test_declared_pilot_exception_never_hides_an_executed_final_seed(tmp_path):
    module = cli()
    cfg = tiny_protocol()
    cfg["allowed_pilot_archives"] = ["outputs/pilot"]
    (tmp_path / "configs").mkdir()
    archive = tmp_path / "outputs/pilot"
    archive.mkdir(parents=True)
    (archive / "frozen_protocol.json").write_text(json.dumps({
        "stage": "pilot", "protocol": cfg, "sources": {}}))
    (archive / "result.json").write_text(json.dumps({
        "seed": cfg["seed_ranges"]["assessment"][0], "stage": "assessment"}))
    with pytest.raises(ValueError, match="Executed seed collision"):
        module.validate_seed_separation(cfg, tmp_path)


def test_historical_overlap_is_rejected_before_freezing(tmp_path):
    module = cli()
    cfg = tiny_protocol()
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/old.json").write_text(json.dumps({
        "seed_ranges": {"assessment": [2147483700, 2147483800]}}))
    with pytest.raises(ValueError, match="collision"):
        module.validate_seed_separation(cfg, tmp_path)

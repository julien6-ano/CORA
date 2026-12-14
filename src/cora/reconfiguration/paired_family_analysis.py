"""Paired scene-level analysis with an explicitly declared comparison family.

This module cannot verify preregistration, reference coverage, or independence.
It never drops failed or missing scenes to form a complete-case estimate.
"""

from __future__ import annotations

import hashlib
import json
import numpy as np

from .confirmatory_analysis import paired_regret_bounds, paired_scene_bootstrap


def analyze_paired_family(records, *, expected_scenes, family, context, calibration,
                          model_bound_risk, noise_bound_risk,
                          seed, repetitions=10000, alpha_scene=.04,
                          alpha_reference=.01, minimum_expected_tail_draws=20):
    """Analyze a caller-declared family of paired simple-regret differences.

    ``family`` declares every primary comparison, including other contexts, as
    (name, context, method, comparator). A hash records the declaration but
    does not establish when it was frozen. Only ``context`` is analyzed here.
    ``expected_scenes`` lists all scheduled independent scene identifiers. Each
    successful record contains ``scene``, ``status='ok'``, integer ``selected``
    indices keyed by method, and vectors ``lower``, ``upper``, ``costs`` and
    boolean ``reachable``. Reachability is declared, not independently proved.
    A failed record has its scene and status ``failed``. Reference bands must
    jointly cover the relevant return values across this family at the declared
    external alpha. A bootstrap conditional on a common calibration bank is
    conditional inference only; it does not account for a fresh calibration.
    Model/noise risks are external, simultaneous-across-family declarations,
    or None for assumed/unverified bounds. They concern certificates rather
    than the reference/bootstrap coverage of the empirical paired comparison.
    """
    if calibration not in {"fixed_shared", "independent_per_scene", "none"}:
        raise ValueError("Declare the calibration dependence")
    if type(seed) is not int or seed < 0 or type(repetitions) is not int or repetitions < 1000:
        raise ValueError("Use a nonnegative seed and at least 1000 bootstrap repetitions")
    if not 0 < alpha_scene < 1 or not 0 <= alpha_reference < 1 or alpha_scene + alpha_reference >= 1:
        raise ValueError("Invalid error budgets")
    for risk in (model_bound_risk, noise_bound_risk):
        if risk is not None and (isinstance(risk, bool) or not isinstance(risk, (int, float))
                                 or not np.isfinite(risk) or not 0 <= risk < 1):
            raise ValueError("Model and noise risks must be None or probabilities")
    if model_bound_risk is not None and noise_bound_risk is not None and model_bound_risk + noise_bound_risk >= 1:
        raise ValueError("Invalid total model and noise error budget")
    if type(minimum_expected_tail_draws) is not int or minimum_expected_tail_draws < 1:
        raise ValueError("A positive minimum expected tail count is required")
    scenes = tuple(expected_scenes)
    if not scenes or any(not isinstance(s, str) or not s for s in scenes) or len(set(scenes)) != len(scenes):
        raise ValueError("Expected scenes must be distinct nonempty strings")
    if not isinstance(context, str) or not context:
        raise ValueError("An explicit context is required")
    if not family or any(not isinstance(c, (tuple, list)) or len(c) != 4
                              or any(not isinstance(v, str) or not v for v in c)
                              or c[2] == c[3] for c in family):
        raise ValueError("Declare named context-method-comparator comparisons")
    if len({c[0] for c in family}) != len(family) or len({tuple(c[1:]) for c in family}) != len(family):
        raise ValueError("Comparison names and method pairs must be unique")
    comparisons = [(name, method, comparator) for name, group, method, comparator in family if group == context]
    if not comparisons:
        raise ValueError("The context has no declared comparisons")
    family_hash = hashlib.sha256(json.dumps(family, ensure_ascii=True, separators=(',', ':')).encode()).hexdigest()
    tail_draws = repetitions * alpha_scene / (2 * len(family))
    by_scene = {}
    for row in records:
        if not isinstance(row, dict) or row.get("scene") not in scenes or row.get("status") not in {"ok", "failed"}:
            raise ValueError("Every record must have a scheduled scene and explicit status")
        if row["scene"] in by_scene:
            raise ValueError("Duplicate scene records")
        if row["status"] == "ok" and not isinstance(row.get("selected"), dict):
            raise ValueError("Successful records require selections keyed by method")
        by_scene[row["scene"]] = row
    missing = [s for s in scenes if s not in by_scene]
    failed = [s for s in scenes if s in by_scene and by_scene[s]["status"] == "failed"]
    scope = ("conditional_on_fixed_shared_calibration" if calibration == "fixed_shared"
             else "conditional_on_declared_scene_independence")
    output = {"expected_scene_count": len(scenes), "missing_scenes": missing,
              "failed_scenes": failed, "family_size": len(family),
              "declared_family_sha256": family_hash, "context": context,
              "other_contexts_in_family": sorted({c[1] for c in family if c[1] != context}),
              "model_bound_risk_external": model_bound_risk,
              "noise_bound_risk_external": noise_bound_risk,
              "model_noise_coverage_verified": False,
              "expected_bootstrap_tail_draws": tail_draws,
              "bootstrap_resolution_note": "tail-count threshold is a heuristic, not a coverage guarantee",
              "calibration": calibration, "inference_scope": scope,
              "predeclaration_verified": False, "reference_coverage_verified": False,
              "reachability_verified": False,
              "comparisons": {}}
    for index, (name, method, comparator) in enumerate(comparisons):
        unavailable = [s for s in scenes if s not in by_scene or by_scene[s]["status"] != "ok"
                       or method not in by_scene[s].get("selected", {})
                       or comparator not in by_scene[s].get("selected", {})]
        result = {"method": method, "comparator": comparator,
                  "unavailable_scenes": unavailable, "analysis": None}
        if unavailable:
            result["status"] = "incomplete_no_complete_case_estimate"
            output["comparisons"][name] = result
            continue
        bounds = []
        for scene in scenes:
            row = by_scene[scene]
            try:
                reachable = np.asarray(row["reachable"])
                if reachable.ndim != 1 or reachable.dtype != np.bool_ or len(reachable) != len(row["costs"]):
                    raise ValueError("Each scene needs a declared boolean reachability vector")
                for chosen in (row["selected"][method], row["selected"][comparator]):
                    if not isinstance(chosen, (int, np.integer)) or isinstance(chosen, (bool, np.bool_)) or not 0 <= chosen < len(reachable):
                        raise ValueError("Each selection must be a valid catalog index")
                    if not reachable[chosen]:
                        raise ValueError("Selected organization is declared unreachable")
                lo, hi = paired_regret_bounds([row["lower"]], [row["upper"]], [row["costs"]],
                    [row["selected"][method]], [row["selected"][comparator]])
            except KeyError as exc:
                raise ValueError("Successful records require reference bounds, costs and selections") from exc
            bounds.append((lo[0], hi[0]))
        bounds = np.asarray(bounds)
        if alpha_reference == 0 and np.any(bounds[:, 0] != bounds[:, 1]):
            raise ValueError("Non-exact reference intervals need a declared external risk budget")
        if tail_draws < minimum_expected_tail_draws:
            result["status"] = "insufficient_bootstrap_tail_resolution"
            output["comparisons"][name] = result
            continue
        result["analysis"] = paired_scene_bootstrap(bounds[:, 0], bounds[:, 1],
            family_size=len(family), seed=seed + index, repetitions=repetitions,
            alpha_scene=alpha_scene, alpha_reference=alpha_reference)
        result["status"] = result["analysis"]["interval_status"]
        output["comparisons"][name] = result
    return output

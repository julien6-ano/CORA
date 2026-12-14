"""Common prospective analysis for fixed-design CORA experiments.

Selectors receive public data only. Independent reference estimates are used
only by ``evaluate``; finite Monte Carlo references are not population truths.
None of the routines authorizes real-world deployment.
"""
from __future__ import annotations

from collections import defaultdict
import numpy as np

from .box_reconstruction import affine_box_intervals
from .identified_set import identified_intervals

FORMAT = "cora-prospective-scene-v1"
METHODS = ("cora", "status_quo", "best_observed", "point_estimate", "best_observed_mean")


def _index_list(value, n, name):
    if not isinstance(value, list) or not value or any(type(i) is not int or i < 0 or i >= n for i in value) or len(set(value)) != len(value):
        raise ValueError(f"{name} must be a nonempty list of unique catalogue indices")
    return value


def validate_scene(scene):
    if scene.get("format") != FORMAT or not isinstance(scene.get("domain"), str) or not isinstance(scene.get("context"), str) or type(scene.get("scene_seed")) is not int:
        raise ValueError("Scene identity or format is invalid")
    states = scene["states"]
    if not isinstance(states, list) or not states or len({str(s) for s in states}) != len(states):
        raise ValueError("The catalogue must contain unique states")
    n = len(states)
    x = np.asarray(scene["features"], dtype=float)
    if x.ndim != 2 or x.shape[0] != n or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Features must be a finite matrix with one row per state")
    baseline = scene["baseline"]
    if type(baseline) is not int or not 0 <= baseline < n:
        raise ValueError("Invalid baseline")
    accessible = _index_list(scene["accessible"], n, "accessible")
    targets = _index_list(scene["targets"], n, "targets")
    experiments = _index_list(scene["experiments"], n, "experiments")
    if baseline not in experiments or baseline not in targets or not set(experiments) <= set(accessible):
        raise ValueError("Baseline must be observed and reachable; all probes must be accessible")
    costs = scene["costs"]
    if not isinstance(costs, list) or len(costs) != n:
        raise ValueError("Costs need one value per state")
    try:
        c = np.array([np.inf if v is None else float(v) for v in costs])
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid costs") from exc
    if np.isnan(c).any() or np.any(c < 0) or c[baseline] != 0 or not np.isfinite(c[targets]).all():
        raise ValueError("Targets need finite nonnegative costs and baseline cost must be zero")
    means = np.asarray(scene["means"], dtype=float)
    radii = np.asarray(scene["radii"], dtype=float)
    if means.shape != (len(experiments),) or radii.shape != means.shape or not np.isfinite(means).all() or not np.isfinite(radii).all() or np.any(radii < 0):
        raise ValueError("Observations need finite means and nonnegative radii")
    eta = scene["structural_bound"]
    if isinstance(eta, bool) or not isinstance(eta, (int, float)) or not np.isfinite(eta) or eta < 0:
        raise ValueError("structural_bound must be finite and nonnegative")
    assumptions = scene.get("assumptions", {})
    if set(assumptions) != {f"H{i}" for i in range(1, 6)} or any(not isinstance(v, str) or not v for v in assumptions.values()):
        raise ValueError("Explicit statuses for H1-H5 are required")
    seeds = scene.get("seeds", {})
    if set(seeds) != {"development", "calibration", "observations", "reference"} or any(not isinstance(v, list) or any(type(s) is not int for s in v) or len(set(v)) != len(v) for v in seeds.values()):
        raise ValueError("Four explicit seed lists are required")
    for i, first in enumerate(seeds):
        for second in list(seeds)[i+1:]:
            if set(seeds[first]) & set(seeds[second]):
                raise ValueError(f"Seed partitions overlap: {first}, {second}")
    reference = scene.get("reference_means")
    if reference is not None:
        ref = np.asarray(reference, dtype=float)
        if ref.shape != (n,) or not np.isfinite(ref).all():
            raise ValueError("Reference means must cover the catalogue")
        rr = scene.get("metadata", {}).get("reference_radii")
        if rr is not None:
            rr = np.asarray(rr, dtype=float)
            if rr.shape != (n,) or not np.isfinite(rr).all() or np.any(rr < 0):
                raise ValueError("Reference radii must be nonnegative and cover the catalogue")
    return scene


def select(features, experiments, means, radii, costs, structural_bound, baseline, targets,
           *, compact_support=False):
    """Make fixed-design proposals without accepting reference values.

    ``cora`` is the suggestion from the affine optimal-box reconstruction;
    it is never labelled an unconditional or operational certificate.
    """
    x = np.asarray(features, dtype=float)
    e = np.asarray(experiments, dtype=int)
    y = np.asarray(means, dtype=float)
    rho = np.asarray(radii, dtype=float)
    c = np.array([np.inf if v is None else float(v) for v in costs])
    result = affine_box_intervals(x, e, y, rho, c, structural_bound, baseline=baseline,
                                  targets=targets, compact_support=compact_support)
    # Feasibility diagnostic never changes the selector or confers authorization.
    compatible = identified_intervals(x, e, y-rho, y+rho, c, baseline=baseline,
                                      targets=targets, structural_bound=structural_bound,
                                      assumptions_established=False)
    base_mean = y[np.flatnonzero(e == baseline)[0]]
    base_radius = rho[np.flatnonzero(e == baseline)[0]]
    observed = [(0.0 if i == baseline else float(y[j] - base_mean - c[i] - rho[j] - base_radius), int(i))
                for j, i in enumerate(e) if i in targets]
    # Secondary, non-conservative comparator: identical observations and
    # deployment costs, but ranks the observed means without confidence bounds.
    observed_mean = [(0.0 if i == baseline else float(y[j] - base_mean - c[i]), int(i))
                     for j, i in enumerate(e) if i in targets]
    # Deterministic tie-breaking favors the status quo and then catalogue order.
    def argmax(items):
        best = max(v for v, _ in items)
        if any(i == baseline and v >= best - 1e-8 for v, i in items):
            return int(baseline)
        return min(i for v, i in items if v >= best - 1e-8)
    point = [(row["center"], row["target"]) for row in result["intervals"] if row["identifiable"]]
    selected = {"cora": result["suggested_index"] if compatible["status"] not in ("inconsistent_model", "numerical_failure") else int(baseline), "status_quo": int(baseline),
                "best_observed": argmax(observed), "point_estimate": argmax(point),
                "best_observed_mean": argmax(observed_mean)}
    return {"methods": selected, "affine": result, "model_status": compatible["status"],
            "adoption_authorized": False,
            "selection_information": "fixed public observations, costs and features only"}


def evaluate(scene, selection):
    """Evaluate frozen proposals against independent reference estimates.

    Reference uncertainty is retained as a contrast interval when simultaneous
    reference radii are supplied; without radii coverage is only descriptive.
    """
    validate_scene(scene)
    b, targets, experiments = scene["baseline"], scene["targets"], scene["experiments"]
    rows = selection["affine"]["intervals"]
    finite = [r for r in rows if r["identifiable"]]
    untested = [r for r in finite if r["target"] not in experiments]
    c1 = {"target_count": len(targets), "identifiable_fraction": len(finite)/len(targets),
          "finite_fraction": len(finite)/len(targets),
          "mean_finite_width": float(np.mean([2*r["radius"] for r in finite])) if finite else None,
          "mean_untested_finite_width": float(np.mean([2*r["radius"] for r in untested])) if untested else None,
          "mean_untested_bias_amplification": float(np.mean([r["bias_amplification"] for r in untested])) if untested else None}
    out = {"format": "cora-prospective-result-v1", "domain": scene["domain"], "context": scene["context"],
           "scene_seed": scene["scene_seed"], "access": scene.get("metadata", {}).get("access", "unspecified"),
           "prefix": scene.get("metadata", {}).get("prefix", len(scene["experiments"])),
           "budget": scene.get("metadata", {}).get("budget"), "assumptions": scene["assumptions"], "C1": c1,
           "C2": {"model_status": selection["model_status"], "bound_status": "conditional on declared assumptions; no deployment authorization"},
           "C3": {}, "methods": selection["methods"], "reference_role": "independent finite reference, not exact unless explicitly established"}
    if scene.get("reference_means") is None:
        out["reference_role"] = "no reference supplied"; return out
    ref = np.asarray(scene["reference_means"], dtype=float)
    c = np.array([np.inf if v is None else float(v) for v in scene["costs"]])
    gain = ref - ref[b] - c
    gain[b] = 0.0
    rr = scene.get("metadata", {}).get("reference_radii")
    rr = None if rr is None else np.asarray(rr, dtype=float)
    statuses = []
    for r in finite:
        i = r["target"]
        spread = 0.0 if i == b else (None if rr is None else rr[i] + rr[b])
        point_covered = bool(r["lower"] - 1e-8 <= gain[i] <= r["upper"] + 1e-8)
        status = "point_covered" if point_covered else "point_violated"
        if spread is not None:
            lo, hi = gain[i]-spread, gain[i]+spread
            status = ("covered" if r["lower"]-1e-8 <= lo and hi <= r["upper"]+1e-8 else
                      "violated" if hi < r["lower"]-1e-8 or lo > r["upper"]+1e-8 else "uncertain")
        statuses.append({"target": i, "status": status, "point_covered": point_covered})
    out["C2"].update({"coverage_by_target": statuses,
        "point_coverage_fraction_of_all_targets": sum(r["point_covered"] for r in statuses)/len(targets),
        "point_simultaneous_coverage_finite": bool(finite) and all(r["point_covered"] for r in statuses),
        "simultaneous_coverage_class": ("unavailable" if rr is None else
            "violated" if any(r["status"] == "violated" for r in statuses) else
            "covered" if finite and all(r["status"] == "covered" for r in statuses) else "uncertain")})
    oracle = max(float(gain[i]) for i in targets)
    for method, i in selection["methods"].items():
        point = float(gain[i]); value = {"selected": i, "gain_reference_point": point,
            "regret_reference_point": max(0.0, oracle-point), "abstained": i == b,
            "selected_untested": i not in experiments, "harmful_reference_point": point < -1e-8}
        if rr is not None:
            gs = 0.0 if i == b else rr[i]+rr[b]
            net = ref-c
            opt_lo = max(net[j]-rr[j] for j in targets)
            opt_hi = max(net[j]+rr[j] for j in targets)
            value.update(gain_reference_interval=[float(point-gs), float(point+gs)],
                regret_reference_interval=[max(0., float(opt_lo-(net[i]+rr[i]))), max(0., float(opt_hi-(net[i]-rr[i])))],
                harmful_reference_class=("harmful" if point+gs < -1e-8 else "not_harmful" if point-gs >= -1e-8 else "uncertain"))
        out["C3"][method] = value
    return out


def analyze_scene(scene):
    validate_scene(scene)
    selection = select(*(scene[k] for k in ("features", "experiments", "means", "radii", "costs", "structural_bound", "baseline", "targets")))
    return {"selection": selection, "evaluation": evaluate(scene, selection)}


def aggregate(results, *, bootstrap_seed=370041, bootstrap_repetitions=5000):
    """Paired scene-level bootstrap; reference MC uncertainty remains separate."""
    if type(bootstrap_repetitions) is not int or bootstrap_repetitions < 100:
        raise ValueError("At least 100 bootstrap repetitions required")
    groups = defaultdict(list)
    for item in results:
        r = item.get("evaluation", item)
        groups[(r["domain"], r["context"], r.get("access", "unspecified"), r.get("prefix"), r.get("budget"))].append(r)
    rng = np.random.default_rng(bootstrap_seed)
    summaries = []
    for (domain, context, access, prefix, budget), rows in sorted(groups.items(), key=lambda item: str(item[0])):
        if len({r["scene_seed"] for r in rows}) != len(rows):
            raise ValueError("Duplicate independent scene seed within a context")
        comparisons = {}
        for other in ("status_quo", "best_observed", "point_estimate"):
            paired = [r for r in rows if "cora" in r["C3"] and other in r["C3"]]
            diffs = np.array([r["C3"]["cora"]["regret_reference_point"]-r["C3"][other]["regret_reference_point"] for r in paired])
            ci = None
            interval_status = "no_data" if not len(diffs) else ("insufficient_scenes" if len(diffs) < 20 else "degenerate_empirical_distribution")
            if len(diffs) >= 20 and np.ptp(diffs) > 0:
                draws = rng.choice(diffs, size=(bootstrap_repetitions, len(diffs)), replace=True).mean(axis=1)
                ci = [float(v) for v in np.quantile(draws, [.025, .975])]
                interval_status = "computed"
            comparisons[other] = {"paired_scenes": len(diffs), "mean_regret_difference": float(diffs.mean()) if len(diffs) else None,
                                  "scene_bootstrap_95_percent": ci, "interval_status": interval_status}
        method_summaries = {}
        for method in METHODS:
            vals = [r["C3"][method] for r in rows if method in r["C3"]]
            if method == "best_observed_mean" and not vals:
                continue
            method_summaries[method] = {
                "evaluated_scenes": len(vals), "missing_reference_scenes": len(rows)-len(vals),
                "mean_regret_reference_point": float(np.mean([v["regret_reference_point"] for v in vals])) if vals else None,
                "mean_gain_reference_point": float(np.mean([v["gain_reference_point"] for v in vals])) if vals else None,
                "abstention_fraction": float(np.mean([v["abstained"] for v in vals])) if vals else None,
                "untested_selection_fraction": float(np.mean([v["selected_untested"] for v in vals])) if vals else None,
                "harmful_reference_point_fraction": float(np.mean([v["harmful_reference_point"] for v in vals])) if vals else None,
                "reference_uncertainty_classes": {k: sum(v.get("harmful_reference_class", "unavailable") == k for v in vals)
                    for k in ("harmful", "not_harmful", "uncertain", "unavailable")}}
        coverage_classes = [r["C2"].get("simultaneous_coverage_class", "unavailable") for r in rows]
        summaries.append({"domain": domain, "context": context, "access": access, "prefix": prefix, "budget": budget, "scene_count": len(rows),
            "mean_identifiable_fraction": float(np.mean([r["C1"]["identifiable_fraction"] for r in rows])),
            "model_status_counts": {s: sum(r["C2"]["model_status"] == s for r in rows) for s in sorted({r["C2"]["model_status"] for r in rows})},
            "simultaneous_coverage_class_counts": {s: coverage_classes.count(s) for s in ("covered", "violated", "uncertain", "unavailable")},
            "method_summaries": method_summaries, "comparisons": comparisons})
    return {"format": "cora-prospective-aggregate-v1", "groups": summaries,
            "unit": "independent scene/territory", "interval_scope": "unadjusted descriptive 95% scene bootstrap; suppressed below 20 scenes and for constant samples; finite reference uncertainty not propagated; not an equivalence test",
            "bootstrap_seed": bootstrap_seed, "bootstrap_repetitions": bootstrap_repetitions}


def compare_design_information(addition_scene, repetition_scene):
    """Compare predeclared designs on the same scene and observation budget.

    ``metadata.observation_counts`` gives episode counts in experiment order.
    Repeating measurements cannot add feature rank. The comparison is
    descriptive and does not establish a population-level effect.
    """
    for scene in (addition_scene, repetition_scene):
        validate_scene(scene)
    for name in ("domain", "context", "scene_seed", "states", "features", "baseline", "accessible", "targets", "costs", "structural_bound"):
        if addition_scene[name] != repetition_scene[name]:
            raise ValueError(f"Design comparison requires matching {name}")
    def counts(scene):
        ns = scene.get("metadata", {}).get("observation_counts")
        if not isinstance(ns, list) or len(ns) != len(scene["experiments"]) or any(type(n) is not int or n < 1 for n in ns):
            raise ValueError("Positive observation_counts aligned with experiments are required")
        return ns
    if sum(counts(addition_scene)) != sum(counts(repetition_scene)):
        raise ValueError("Designs must use the same total observation budget")
    if not set(repetition_scene["experiments"]) < set(addition_scene["experiments"]):
        raise ValueError("Addition must strictly extend the repetition design")
    def info(scene):
        result = select(*(scene[k] for k in ("features", "experiments", "means", "radii", "costs", "structural_bound", "baseline", "targets")))
        rows = [r for r in result["affine"]["intervals"] if r["identifiable"]]
        summary = {"experiment_count": len(scene["experiments"]), "budget": sum(counts(scene)),
                   "identifiable_fraction": len(rows)/len(scene["targets"]),
                   "mean_finite_width": float(np.mean([2*r["radius"] for r in rows])) if rows else None}
        widths = {r["target"]: 2*r["radius"] for r in rows if r["target"] != scene["baseline"]}
        return summary, widths
    addition, add_widths = info(addition_scene)
    repetition, rep_widths = info(repetition_scene)
    common = sorted(set(add_widths) & set(rep_widths))
    difference = float(np.mean([add_widths[t] - rep_widths[t] for t in common])) if common else None
    return {"addition": addition, "repetition": repetition,
            "common_finite_nonbaseline_target_count": len(common),
            "mean_width_difference_common_finite_nonbaseline": difference,
            "interpretation": "Fixed-design descriptive comparison; overall finite-width means may cover different targets. Common-target width differences exclude the zero-width baseline."}

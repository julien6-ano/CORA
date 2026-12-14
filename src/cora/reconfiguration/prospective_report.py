"""Scene-level descriptive report and planned paired comparisons.

Input consists of detailed outputs of ``prospective.analyze_scene`` or their
``evaluation`` members.  Aggregates cannot reconstruct paired observations.
Reference estimates are finite Monte Carlo estimates unless independently
established otherwise; their uncertainty is not propagated by this report.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from statistics import NormalDist

import numpy as np

from .prospective import METHODS

_GROUP_FIELDS = ("domain", "context", "access", "prefix", "budget")
_COMPARATORS = ("status_quo", "best_observed", "point_estimate")
# A practical minimum, not a guarantee of asymptotic validity or power.
_MIN_BOOTSTRAP_SCENES = 20


def _group_key(row):
    return (row["domain"], row["context"], row.get("access", "unspecified"),
            row.get("prefix"), row.get("budget"))


def _group_dict(key):
    return dict(zip(_GROUP_FIELDS, key))


def _rng(seed, key):
    # Separate stable streams make estimates independent of input/group order.
    raw = json.dumps([seed, key], sort_keys=True, separators=(",", ":")).encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(raw).digest()[:8], "big"))


def _mean_interval(values, seed, key, repetitions, alpha=0.05):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"n": 0, "mean": None, "interval": None, "interval_status": "no_data"}
    if not np.isfinite(values).all():
        raise ValueError("Report metrics must be finite")
    interval = None
    status = "insufficient_scenes" if len(values) < _MIN_BOOTSTRAP_SCENES else "degenerate_empirical_distribution"
    if len(values) >= _MIN_BOOTSTRAP_SCENES and np.ptp(values) > 0:
        rng = _rng(seed, key)
        # Chunk draws to avoid allocating repetitions * scene_count all at once.
        draws = np.empty(repetitions)
        for start in range(0, repetitions, 512):
            end = min(start + 512, repetitions)
            draws[start:end] = rng.choice(values, size=(end-start, len(values)), replace=True).mean(axis=1)
        interval = [float(x) for x in np.quantile(draws, [alpha/2, 1-alpha/2])]
        status = "computed"
    return {"n": len(values), "mean": float(values.mean()), "interval": interval, "interval_status": status}


def _wilson(successes, n):
    """Two-sided 95% Wilson score interval for independent scene indicators."""
    if not n:
        return {"successes": 0, "n": 0, "fraction": None, "wilson_95_percent": None}
    z = NormalDist().inv_cdf(.975)
    p = successes / n
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n))/denominator
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/denominator
    return {"successes": successes, "n": n, "fraction": p,
            "wilson_95_percent": [float(max(0, center-half)), float(min(1, center+half))]}


def _metric(rows, section, field, seed, key, repetitions):
    vals = [r[section].get(field) for r in rows]
    observed = [v for v in vals if v is not None]
    out = _mean_interval(observed, seed, key, repetitions)
    out["missing_scenes"] = len(rows)-len(observed)
    out["scene_bootstrap_95_percent"] = out.pop("interval")
    return out


def _family_entries(family, groups):
    if family is None:
        return [(key, comparator) for key in sorted(groups, key=str) for comparator in _COMPARATORS], "exploratory_observed_groups"
    if not isinstance(family, list) or not family:
        raise ValueError("The predeclared family must be a nonempty list")
    entries = []
    for spec in family:
        if not isinstance(spec, dict) or set(spec) != set(_GROUP_FIELDS) | {"comparator"}:
            raise ValueError("Each family entry needs domain, context, access, prefix, budget and comparator")
        if spec["comparator"] not in _COMPARATORS:
            raise ValueError("Unknown comparator")
        key = tuple(spec[k] for k in _GROUP_FIELDS)
        entries.append((key, spec["comparator"]))
    if len(set(entries)) != len(entries):
        raise ValueError("Duplicate planned comparison")
    return entries, "caller_declared_before_analysis"


def report(results, *, family=None, bootstrap_seed=370041, bootstrap_repetitions=5000):
    """Summarize independent scenes and compare CORA with predeclared baselines.

    ``family`` lists comparison dictionaries with all group fields and a
    comparator; its full length is used for Bonferroni, including comparisons
    whose data are missing.  The caller must actually freeze this list before
    seeing final observations.  ``None`` constructs an *exploratory* family
    from observed groups and must not be used for confirmatory inference.
    Corrected intervals cover the planned family asymptotically subject to the
    usual percentile-bootstrap assumptions; no equivalence claim is made.
    Bootstrap intervals are suppressed below 20 scenes; proportions and their
    Wilson intervals remain descriptive even in small pilots.
    """
    if isinstance(results, dict):
        raise ValueError("Detailed scene result list required; aggregate summaries do not retain paired data")
    if type(bootstrap_repetitions) is not int or bootstrap_repetitions < 100:
        raise ValueError("At least 100 bootstrap repetitions required")
    if type(bootstrap_seed) is not int or bootstrap_seed < 0:
        raise ValueError("Bootstrap seed must be a nonnegative integer")
    groups = defaultdict(list)
    designs = defaultdict(list)
    for item in results:
        row = item.get("evaluation", item)
        if row.get("format") != "cora-prospective-result-v1":
            raise ValueError("Expected a detailed prospective scene evaluation")
        key = _group_key(row)
        groups[key].append(row)
        if "design_comparison" in item:
            designs[key].append((row["scene_seed"], item["design_comparison"]))
    if not groups:
        raise ValueError("At least one scene evaluation is required")
    for key, rows in groups.items():
        if len({r["scene_seed"] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate scene seed within group {key}")
        rows.sort(key=lambda r: r["scene_seed"])
    entries, family_status = _family_entries(family, groups)
    summaries = []
    for key, rows in sorted(groups.items(), key=lambda item: str(item[0])):
        c1_fields = ("identifiable_fraction", "finite_fraction", "mean_finite_width",
                     "mean_untested_finite_width", "mean_untested_bias_amplification")
        c1 = {f: _metric(rows, "C1", f, bootstrap_seed, [key, "C1", f], bootstrap_repetitions) for f in c1_fields}
        # A design pair is collected from the same world with equal episode
        # budget, and its difference is resampled at the scene level.
        design_rows = sorted(designs.get(key, []), key=lambda x: x[0])
        design_effects = {}
        for field in ("identifiable_fraction", "mean_finite_width"):
            effects = []
            for _, comparison in design_rows:
                addition, repetition = comparison["addition"], comparison["repetition"]
                if addition["budget"] != repetition["budget"]:
                    raise ValueError("Design comparisons require equal observation budgets")
                a, b = addition.get(field), repetition.get(field)
                if a is not None and b is not None:
                    effects.append(a-b)
            stat = _mean_interval(effects, bootstrap_seed, [key, "design", field], bootstrap_repetitions)
            stat["scene_bootstrap_95_percent"] = stat.pop("interval")
            stat["missing_scenes"] = len(rows)-len(effects)
            design_effects[field] = stat
        for field in ("common_finite_nonbaseline_target_count", "mean_width_difference_common_finite_nonbaseline"):
            values = [comparison[field] for _, comparison in design_rows if comparison.get(field) is not None]
            stat = _mean_interval(values, bootstrap_seed, [key, "design", field], bootstrap_repetitions)
            stat["scene_bootstrap_95_percent"] = stat.pop("interval")
            stat["missing_scenes"] = len(rows)-len(values)
            design_effects[field] = stat
        c1["addition_minus_repetition_same_budget"] = design_effects
        coverage_available = [r["C2"]["point_simultaneous_coverage_finite"] for r in rows
                              if "point_simultaneous_coverage_finite" in r["C2"]]
        coverage_classes = Counter(r["C2"].get("simultaneous_coverage_class", "unavailable") for r in rows)
        model_status = Counter(r["C2"]["model_status"] for r in rows)
        c2 = {"point_simultaneous_coverage_finite": _wilson(sum(coverage_available), len(coverage_available)),
              "point_coverage_missing_scenes": len(rows)-len(coverage_available),
              "simultaneous_coverage_class_counts": {s: coverage_classes[s] for s in ("covered", "violated", "uncertain", "unavailable")},
              "model_status_counts": dict(sorted(model_status.items())),
              "H3_finite_catalogue_diagnostic_counts": dict(sorted(Counter(
                  r.get("H3_diagnostic", {}).get("status", "unavailable") for r in rows).items())),
              "assumption_status_counts": {h: dict(sorted(Counter(r.get("assumptions", {}).get(h, "unreported") for r in rows).items())) for h in (f"H{i}" for i in range(1, 6))}}
        methods = {}
        for method in METHODS:
            available = [r["C3"][method] for r in rows if method in r["C3"]]
            if method == "best_observed_mean" and not available:
                # Old pilot results predate this optional secondary method.
                continue
            values = {}
            for field in ("regret_reference_point", "gain_reference_point"):
                values[field] = _mean_interval([v[field] for v in available], bootstrap_seed, [key, method, field], bootstrap_repetitions)
                values[field]["scene_bootstrap_95_percent"] = values[field].pop("interval")
            for field in ("abstained", "selected_untested", "harmful_reference_point"):
                values[field] = _wilson(sum(bool(v[field]) for v in available), len(available))
            classes = Counter(v.get("harmful_reference_class", "unavailable") for v in available)
            values["harmful_reference_class_counts"] = {s: classes[s] for s in ("harmful", "not_harmful", "uncertain", "unavailable")}
            values["missing_reference_scenes"] = len(rows)-len(available)
            methods[method] = values
        summaries.append({**_group_dict(key), "scene_count": len(rows), "C1": c1, "C2": c2, "C3": methods})
    comparisons = []
    for key, comparator in entries:
        rows = groups.get(key, [])
        differences = [r["C3"]["cora"]["regret_reference_point"] - r["C3"][comparator]["regret_reference_point"]
                       for r in rows if "cora" in r["C3"] and comparator in r["C3"]]
        value = _mean_interval(differences, bootstrap_seed, [key, comparator, "paired_regret"],
                               bootstrap_repetitions, alpha=.05/len(entries))
        value["bonferroni_scene_bootstrap_interval"] = value.pop("interval")
        value["missing_reference_scenes"] = len(rows)-len(differences)
        comparisons.append({**_group_dict(key), "comparator": comparator, **value})
    secondary = []
    for key, rows in sorted(groups.items(), key=lambda item: str(item[0])):
        if not any("best_observed_mean" in r["C3"] for r in rows):
            continue
        differences = [r["C3"]["cora"]["regret_reference_point"] - r["C3"]["best_observed_mean"]["regret_reference_point"]
                       for r in rows if "cora" in r["C3"] and "best_observed_mean" in r["C3"]]
        value = _mean_interval(differences, bootstrap_seed, [key, "best_observed_mean", "paired_regret_secondary"],
                               bootstrap_repetitions)
        value["unadjusted_scene_bootstrap_95_percent"] = value.pop("interval")
        value["missing_reference_or_method_scenes"] = len(rows)-len(differences)
        secondary.append({**_group_dict(key), "comparator": "best_observed_mean", **value})
    return {"format": "cora-prospective-report-v1", "unit": "independent scene or territory within group",
            "family_status": family_status, "family_size": len(entries),
            "nominal_family_confidence": .95, "bootstrap_seed": bootstrap_seed,
            "bootstrap_repetitions": bootstrap_repetitions, "groups": summaries,
            "paired_regret_differences_cora_minus_comparator": comparisons,
            "secondary_paired_regret_differences_cora_minus_best_observed_mean": secondary,
            "limitations": ["Bonferroni applies to the declared comparison family only; bootstrap percentile intervals are approximate, suppressed below 20 scenes or for constant samples, and may be unreliable even above that threshold.",
                "Pilot counts, descriptive means and Wilson intervals do not establish effectiveness or coverage; two-scene pilots provide no confirmatory inference.",
                "Where references are finite Monte Carlo estimates, their uncertainty is not propagated into point coverage, gains, regret, harms, scene bootstrap or Wilson intervals.",
                "Coverage classifications with uncertain reference bounds are reported separately; missing references are not counted as successes or failures.",
                "Design-wide mean finite widths can cover different target sets; the separate common-target comparison excludes the baseline and reports the number of common targets.",
                "Best observed by sample mean is an additional exploratory comparator; its 95% scene bootstrap interval is unadjusted and outside the predeclared primary family.",
                "An interval containing zero does not establish equivalence; no equivalence margin or test is supplied.",
                "Certification remains conditional on declared assumptions and is not established by empirical coverage."]}

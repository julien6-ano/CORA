"""Derive a final-study protocol from a complete, explicitly labelled pilot.

This module never opens final-study observations. Statistical sizing from a
small pilot is only a planning heuristic, not evidence of achieved power.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist, stdev

from .prospective_integrity import verify_pilot_artifact

DOMAINS = {"jaxnav": ("isolated", "shared"), "brasier": ("forecast_day", "open_season")}
ACCESSES = ("full", "restricted")
_FIXED_SIMULATOR_PATHS = {
    "pyproject.toml", "requirements-lock.txt",
    "src/cora/constrained/features.py", "src/cora/reconfiguration/paths.py",
    "src/cora/reconfiguration/physical.py", "src/cora/reconfiguration/prospective_brasier.py",
    "third_party/brasier/pyproject.toml", "third_party/brasier/CORA_PROVENANCE.json",
    "third_party/brasier/src/brasier/env.py", "third_party/brasier/src/brasier/policies.py",
    "third_party/brasier/src/brasier/organization.py", "third_party/brasier/src/brasier/cora_bridge.py",
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path):
    return json.loads(Path(path).read_text())


def _finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _check_simulator_sources(pilot_sources, final_sources):
    """Require the same full BRASIER source tree and named adapter dependencies.

    Lockfile equality documents intended dependencies; it does not verify the
    packages actually loaded on either node.
    """
    prefix = "third_party/brasier/"
    pilot_keys = {p for p in pilot_sources if p.startswith(prefix)} | _FIXED_SIMULATOR_PATHS
    final_keys = {p for p in final_sources if p.startswith(prefix)} | _FIXED_SIMULATOR_PATHS
    if pilot_keys != final_keys or any(not isinstance(pilot_sources.get(p), str)
                                      or not pilot_sources[p]
                                      or pilot_sources[p] != final_sources.get(p) for p in pilot_keys):
        raise ValueError("Pilot and final simulator/controller/adapter source fingerprints differ or are incomplete")
    return {p: pilot_sources[p] for p in sorted(pilot_keys)}


def make_protocol(pilot_manifest, source_sha256, *, jaxnav_effect=0.05, brasier_effect=0.01,
                  minimum_scenes=30, maximum_scenes=100):
    """Produce a protocol without writing or loading any final result.

    Effects are conventional *absolute* regret differences in each domain's
    output units, not author-validated practical significance thresholds.
    The bounded normal-approximation calculation cannot establish power.
    """
    path = Path(pilot_manifest).resolve()
    pilot = _json(path)
    config = pilot.get("config", {})
    if pilot.get("status") != "complete" or config.get("stage") != "pilot" or config.get("format") != "cora-prospective-campaign-v1":
        raise ValueError("A completed prospective pilot manifest is required")
    if not pilot.get("source_sha256") or not pilot.get("config_sha256"):
        raise ValueError("Pilot source and configuration provenance are required")
    if not isinstance(source_sha256, dict) or not source_sha256:
        raise ValueError("Final source fingerprints are required")
    simulation_sources = _check_simulator_sources(pilot["source_sha256"], source_sha256)
    seeds = config.get("scene_seeds")
    if (not isinstance(seeds, list) or len(seeds) < 2 or len(set(seeds)) != len(seeds)
            or any(type(seed) is not int or seed < 0 for seed in seeds)):
        raise ValueError("Pilot needs at least two unique independent scene seeds")
    controlled_pilot = config.get("controlled")
    if (not isinstance(controlled_pilot, dict)
            or type(controlled_pilot.get("count")) is not int or controlled_pilot["count"] < 1
            or type(controlled_pilot.get("master_seed")) is not int or controlled_pilot["master_seed"] < 0):
        raise ValueError("A declared controlled-pilot seed range is required")
    pilot_control_seeds = set(range(controlled_pilot["master_seed"],
                                    controlled_pilot["master_seed"] + controlled_pilot["count"]))
    final_control_seeds = set(range(996000, 996100))
    if pilot_control_seeds & final_control_seeds or set(seeds) & final_control_seeds:
        raise ValueError("Pilot and final controlled scene seeds overlap")
    controlled_results_path = path.parent / "controlled_results.json"
    controlled_report_path = path.parent / "controlled_report.json"
    verify_pilot_artifact(path.parent, pilot, controlled_results_path)
    verify_pilot_artifact(path.parent, pilot, controlled_report_path)
    controlled_results = _json(controlled_results_path)
    controlled_report = _json(controlled_report_path)
    controlled_keys = [(r.get("evaluation", {}).get("context"), r.get("evaluation", {}).get("scene_seed"))
                       for r in controlled_results]
    expected_controlled = {(condition, seed) for condition in ("valid", "stress") for seed in pilot_control_seeds}
    if (len(controlled_keys) != len(expected_controlled) or set(controlled_keys) != expected_controlled
            or any(r.get("evaluation", {}).get("domain") != "controlled" for r in controlled_results)
            or controlled_report.get("format") != "cora-prospective-report-v1"):
        raise ValueError("The controlled pilot must include every valid and stress scene and its report")
    if set(config.get("access", [])) != set(ACCESSES):
        raise ValueError("Pilot must cover both access conditions")
    for domain, contexts in DOMAINS.items():
        if set(config.get(domain, {}).get("contexts", [])) != set(contexts):
            raise ValueError(f"Pilot must cover both {domain} contexts")
    results_path = path.parent / "results.json"
    verify_pilot_artifact(path.parent, pilot, results_path)
    results = _json(results_path)
    expected_count = len(seeds) * len(ACCESSES) * sum(map(len, DOMAINS.values()))
    if (not isinstance(results, list) or len(results) != expected_count
            or pilot.get("completed_analyses") != expected_count):
        raise ValueError("The complete pilot must include every planned scene analysis")
    if type(minimum_scenes) is not int or type(maximum_scenes) is not int or not 2 <= minimum_scenes <= maximum_scenes:
        raise ValueError("Require 2 <= minimum_scenes <= maximum_scenes")
    effects = {"jaxnav": _finite_number(jaxnav_effect, "jaxnav effect"),
               "brasier": _finite_number(brasier_effect, "brasier effect")}
    if min(effects.values()) <= 0:
        raise ValueError("Planning effects must be positive")
    groups = {(domain, context, access): [] for domain, contexts in DOMAINS.items()
              for context in contexts for access in ACCESSES}
    file_hashes = {}
    for item in results:
        if not isinstance(item, dict) or not isinstance(item.get("evaluation"), dict):
            raise ValueError("Detailed prospective pilot results are required")
        row = item["evaluation"]
        key = (row.get("domain"), row.get("context"), row.get("access"))
        if row.get("format") != "cora-prospective-result-v1" or key not in groups or row.get("scene_seed") not in seeds:
            raise ValueError("Unexpected pilot group or scene")
        # Cross-check complete combined records against individually archived records.
        result_file = path.parent / key[0] / key[1] / str(row["scene_seed"]) / key[2] / "result.json"
        verify_pilot_artifact(path.parent, pilot, result_file)
        if _json(result_file) != item:
            raise ValueError("Pilot combined and individual result records differ")
        file_hashes[str(result_file.relative_to(path.parent))] = digest(result_file)
        domain_cfg = config[key[0]]
        prefix = domain_cfg["prefix"] if key[0] == "jaxnav" else domain_cfg["experiment_count"]
        budget = None if key[0] == "jaxnav" else prefix * domain_cfg["observation_repetitions"]
        if row.get("prefix") != prefix or row.get("budget") != budget:
            raise ValueError("Pilot prefix or budget differs from frozen configuration")
        try:
            cora = _finite_number(row["C3"]["cora"]["regret_reference_point"], "CORA regret")
            observed = _finite_number(row["C3"]["best_observed"]["regret_reference_point"], "baseline regret")
        except KeyError as exc:
            raise ValueError("Paired pilot regret is required") from exc
        groups[key].append((row["scene_seed"], cora - observed))
    if any({seed for seed, _ in rows} != set(seeds) or len(rows) != len(seeds) for rows in groups.values()):
        raise ValueError("Missing or duplicate pilot scene in a stratum")
    family = []
    sizing = []
    # Bonferroni across the eight two-sided primary comparisons.
    z_alpha = NormalDist().inv_cdf(1 - .05/(2*len(groups)))
    z_power = NormalDist().inv_cdf(.8)
    for (domain, context, access), rows in sorted(groups.items()):
        domain_cfg = config[domain]
        prefix = domain_cfg["prefix"] if domain == "jaxnav" else domain_cfg["experiment_count"]
        budget = None if domain == "jaxnav" else prefix*domain_cfg["observation_repetitions"]
        family.append({"domain": domain, "context": context, "access": access, "prefix": prefix,
                       "budget": budget, "comparator": "best_observed"})
        deviation = stdev(value for _, value in rows)
        # An observed zero variance, especially with n=2, does not justify n=0.
        estimate = None if deviation == 0 else math.ceil(((z_alpha + z_power)*deviation/effects[domain])**2)
        sizing.append({"domain": domain, "context": context, "access": access,
                       "pilot_scenes": len(rows), "paired_difference_sd": deviation,
                       "planning_absolute_effect": effects[domain], "unbounded_normal_approximation_n": estimate})
    finite_n = [s["unbounded_normal_approximation_n"] for s in sizing if s["unbounded_normal_approximation_n"] is not None]
    desired = max([minimum_scenes, *finite_n])
    selected_n = min(maximum_scenes, desired)
    insufficient = len(seeds) < 10
    unestimable = any(s["unbounded_normal_approximation_n"] is None for s in sizing)
    capped = desired > maximum_scenes
    # Seed stream is deterministic and specific to the sealed pilot, with explicit
    # scene-level separation. It never uses final outcomes or iteration timing.
    manifest_hash = digest(path)
    final_seeds = []
    i = 0
    while len(final_seeds) < selected_n:
        candidate = int.from_bytes(hashlib.sha256(f"cora-final-v1/{manifest_hash}/{i}".encode()).digest()[:4], "big") & 0x7fffffff
        i += 1
        if candidate not in seeds and candidate not in final_seeds and candidate not in pilot_control_seeds and candidate not in final_control_seeds:
            final_seeds.append(candidate)
    final = deepcopy(config)
    final.update(stage="final", purpose="Prospective fixed-design evaluation; claims remain conditional",
                 scene_seeds=final_seeds, controlled={"count": 100, "master_seed": 996000},
                 pilot_manifest_sha256=manifest_hash,
                 final_source_sha256=deepcopy(source_sha256),
                 primary_analysis={"family": family, "metric": "paired scene regret difference: CORA minus best_observed",
                     "confidence": 0.95, "multiplicity": "Bonferroni across all 8 planned comparisons",
                     "interval": "scene-level percentile bootstrap, approximate", "bootstrap_repetitions": 5000,
                     "bootstrap_seed": 370041, "reference_uncertainty": "not propagated into bootstrap; report separately",
                     "missing_data": "report all missing strata; no imputation; do not reduce family size"},
                 exclusions={"outcome_based": "prohibited: no exclusions based on outcomes, regret, coverage, or method performance",
                     "technical_or_invalid": "document each failure or invalid record with reason, seed, stratum and immutable artifact; retain original records and logs",
                     "missing": "no imputation; disclose all missing counts and strata; a complete primary merged report requires every planned shard and scene",
                     "retries": "no silent retry: record every attempt, reason and outcome; use a new immutable directory for each whole-shard retry"},
                 resource_accounting={"observation_episodes": "count the decision observation budget per scene and organization",
                     "calibration_and_reference_episodes": "count calibration and exhaustive reference episodes separately from decision observations, per domain and scene",
                     "reproducibility": "record reproduction attempts, seeds, results and resources separately; do not count them as new independent evaluation scenes",
                     "compute": "record elapsed time, memory and allocated compute per shard and per reproduction attempt separately; disclose any missing phase-specific timing",
                     "timing_limit": "the current runner does not separately time reference generation; elapsed shard time combines all phases"},
                 freeze_provenance={"frozen_at_utc": None,
                     "clock_limit": "UTC timestamp from the machine clock at file creation; not an independently trusted timestamp",
                     "allocation_requirement": "archive and verify the protocol file SHA-256 before every resource allocation"},
                 sample_size_basis={"method": "normal approximation, paired SD, two-sided familywise alpha 0.05, nominal power 0.80; capped",
                     "conventional_effects_not_author_validated": effects, "minimum_scenes_per_group": minimum_scenes,
                     "maximum_scenes_per_group": maximum_scenes, "unbounded_selected_n": desired,
                     "selected_scenes_per_group": selected_n, "capped": capped,
                     "variance_unestimable": unestimable, "pilot_insufficient_for_reliable_power": insufficient,
                     "achieved_power_guaranteed": False, "by_group": sizing},
                 pilot_provenance={"manifest_sha256": manifest_hash, "results_sha256": digest(results_path),
                                   "controlled_results_sha256": digest(controlled_results_path),
                                   "controlled_report_sha256": digest(controlled_report_path),
                                   "per_scene_result_sha256": file_hashes,
                                   "matched_simulator_source_sha256": simulation_sources},
                 limitations=["H3 bounds are inherited from the pilot configuration, frozen assumptions, not established bounds.",
                   "Final scenes are distinct from pilot scenes. BRASIER episode partitions use domain-separated keys.",
                   "Planning effects are conventional and have not been validated by authors; power is not guaranteed, especially for a two-scene pilot, zero variance or a capped sample size.",
                   "Actual graph transitions are not executed; final organization is installed atomically.",
                   "BRASIER exhaustive reference means are finite independent Monte Carlo estimates; their uncertainty is not propagated into bootstrap intervals.",
                   "Identical simulator and dependency-lock hashes do not establish that the same runtime library versions were loaded; compare node provenance before interpreting calibration transfer.",
                   "This protocol does not complete controlled H3/H4 sensitivity tests, the expanded campaign or a third benchmark."])
    return final


def write_protocol(path, protocol):
    """Create once, timestamping the actual frozen file using the local UTC clock."""
    frozen = deepcopy(protocol)
    provenance = frozen.get("freeze_provenance")
    if not isinstance(provenance, dict) or provenance.get("frozen_at_utc") is not None:
        raise ValueError("An unfrozen protocol with an empty UTC timestamp is required")
    provenance["frozen_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    payload = json.dumps(frozen, indent=2, allow_nan=False) + "\n"
    with Path(path).open("x", encoding="utf-8") as handle:
        handle.write(payload)

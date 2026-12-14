"""Isolated-process worker for native resource measurements.

Training and tuning are accepted only if explicitly declared not used. Optional
independent calibration is charged from an integrity-checked evidence record;
its statistical validity remains a separate question. The individual environment
and its first JIT compilation are inside the worker. No guarantees from published
methods are inherited by the adaptations.
"""
from __future__ import annotations

import resource
import hashlib
import json
import math
from pathlib import Path
import sys
import time

from .native_identity import native_execution_identity


METHODS = frozenset({"cora", "best_observed_mean", "best_observed_lcb", "status_quo", "uniform_tabular",
                     "rage_budgeted", "alieva_single_phase", "od_linbai"})
NORMALIZATION = "native-support-affine-v1"


def catalogue_fingerprint(adapter):
    """Hash the actual organization ordering and features used by the selector."""
    payload = {"states": [[int(v) for v in state] for state in adapter.states],
               "features": adapter.features.tolist(), "baseline": int(adapter.baseline)}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def validate_reference_keys(spec, actual_reference_keys, actual_decision_keys):
    """Check actual banks against the complete key list fixed in the spec.

    An evaluator must call this before collecting references. An empty declared
    list means no references are allowed. The worker itself collects none.
    """
    from .full_budget_pilot_protocol import episode_keys, validate_episode_partitions
    planned = spec.get("reference_keys")
    if not isinstance(planned, list):
        raise ValueError("All planned reference keys must be declared explicitly")
    full_decision = episode_keys(spec["seed"], spec["domain"], "decision",
                                 spec["total_data_budget"]["episodes"])
    validate_episode_partitions(decision=full_decision, reference=planned)
    if actual_reference_keys != planned:
        raise ValueError("Actual reference keys differ from the complete declared bank")
    if actual_decision_keys != full_decision[:len(actual_decision_keys)]:
        raise ValueError("Actual decision keys differ from the declared decision stream")
    return True


def validate_spec(spec):
    if spec.get("format") != "cora-isolated-budget-worker-v1":
        raise ValueError("Invalid worker specification")
    if spec.get("intended_use", "development") != "development":
        raise ValueError("Only development use is supported; confirmatory validity is not verified")
    if spec.get("method") not in METHODS or spec.get("domain") not in ("jaxnav", "brasier"):
        raise ValueError("Unsupported method or domain")
    if (type(spec.get("seed")) is not int or not 0 <= spec["seed"] < 2**31
            or type(spec.get("horizon")) is not int or spec["horizon"] < 1):
        raise ValueError("Invalid scene seed or horizon")
    if spec.get("access") not in ("full", "restricted"):
        raise ValueError("The access condition must be fixed")
    if type(spec.get("compact_support", False)) is not bool:
        raise ValueError("compact_support must be a boolean")
    expected_contexts = {"jaxnav": ("isolated", "shared"), "brasier": ("forecast_day", "open_season")}
    if spec.get("context") not in expected_contexts[spec["domain"]]:
        raise ValueError("Invalid domain context")
    prep = spec.get("preparation")
    if not isinstance(prep, dict) or set(prep) != {"training", "tuning", "calibration"}:
        raise ValueError("All preparation phases must be explicitly declared")
    for phase in ("training", "tuning"):
        declaration = prep[phase]
        if (not isinstance(declaration, dict) or declaration.get("status") != "not_used"
                or not isinstance(declaration.get("reason"), str) or not declaration["reason"].strip()):
            raise ValueError(f"Unknown or uninstrumented {phase} cost")
    delta = spec.get("delta")
    if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not 0 < delta < 1:
        raise ValueError("A confidence error delta in (0,1) is required")
    budget = spec.get("total_data_budget")
    if (not isinstance(budget, dict) or set(budget) != {"episodes", "steps"}
            or any(type(budget[k]) is not int or budget[k] < 0 for k in budget)):
        raise ValueError("Total data budget must include integer episode and step limits")
    validate_reference_keys(spec, spec.get("reference_keys"), [])
    _calibration(spec)
    return True


def _calibration(spec):
    """Verify independent calibration cost provenance, not statistical validity."""
    declaration = spec["preparation"]["calibration"]
    if not isinstance(declaration, dict):
        raise ValueError("Unknown or uninstrumented calibration cost")
    eta = spec.get("structural_bound")
    if isinstance(eta, bool) or not isinstance(eta, (int, float)) or not math.isfinite(eta) or eta < 0:
        raise ValueError("A finite nonnegative model bound is required")
    if declaration.get("status") == "not_used":
        if not declaration.get("reason") or eta != .5:
            raise ValueError("Uncalibrated model bound requires support-based 0.5 and a reason")
        return {"episodes": 0, "steps": 0, "wall_seconds": 0., "cpu_seconds": 0.,
                "scope": "no calibration data; 0.5 bound conditional on support"}
    if declaration.get("status") != "measured_independent":
        raise ValueError("Unknown or uninstrumented calibration cost")
    path = Path(declaration.get("evidence", ""))
    if not path.is_file():
        raise ValueError("Independent calibration evidence is missing")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != declaration.get("sha256"):
        raise ValueError("Independent calibration evidence hash mismatch")
    try:
        evidence = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as error:
        raise ValueError("Invalid calibration evidence") from error
    if not isinstance(evidence, dict) or evidence.get("format") != "cora-independent-calibration-v1":
        raise ValueError("Invalid calibration evidence format")
    if (evidence.get("domain") != spec["domain"] or evidence.get("context") != spec["context"]
            or evidence.get("horizon") != spec["horizon"] or evidence.get("normalization") != NORMALIZATION
            or evidence.get("structural_bound") != eta):
        raise ValueError("Calibration domain, context, horizon, normalization or bound mismatch")
    fingerprint = evidence.get("catalogue_fingerprint")
    if (not isinstance(fingerprint, str) or len(fingerprint) != 64
            or any(c not in "0123456789abcdef" for c in fingerprint)):
        raise ValueError("Calibration catalogue and features fingerprint is required")
    scenes, keys = evidence.get("scene_seeds"), evidence.get("episode_keys")
    if (not isinstance(scenes, list) or not scenes or
            any(type(s) is not int or s < 0 for s in scenes) or len(scenes) != len(set(scenes))
            or spec["seed"] in scenes):
        raise ValueError("Calibration and decision scene seeds must be independent")
    if (not isinstance(keys, list) or any(type(k) is not int or not 0 <= k < 2**32 for k in keys)
            or len(keys) != len(set(keys))):
        raise ValueError("Calibration keys must be distinct integers")
    from .full_budget_pilot_protocol import episode_keys
    reference_keys = spec.get("reference_keys")
    validate_reference_keys(spec, reference_keys, [])
    # Guard the entire maximum possible decision stream under the shared total
    # budget, not only the data available after one particular calibration.
    forbidden = set(episode_keys(spec["seed"], spec["domain"], "decision",
                                 spec["total_data_budget"]["episodes"]))
    if forbidden.intersection(reference_keys):
        raise ValueError("Decision and reference episode keys overlap")
    forbidden.update(reference_keys)
    if forbidden.intersection(keys):
        raise ValueError("Calibration and decision/reference episode keys overlap")
    episodes, steps = evidence.get("episodes"), evidence.get("steps")
    usage = evidence.get("episode_key_usage", [1] * len(keys))
    if (type(episodes) is not int or episodes < 1 or type(steps) is not int or steps < episodes
            or not isinstance(usage, list) or len(usage) != len(keys)
            or any(type(n) is not int or n < 1 for n in usage) or sum(usage) != episodes):
        raise ValueError("Calibration episode, key and step counts are inconsistent")
    if any(n > 1 for n in usage):
        catalogue_size, paired = evidence.get("catalogue_size"), evidence.get("paired_scene_keys")
        if (type(catalogue_size) is not int or catalogue_size < 2 or not isinstance(paired, list)
                or len(paired) != len(scenes) or any(n != catalogue_size for n in usage)):
            raise ValueError("Paired calibration requires complete catalogue metadata")
        flattened, paired_scenes = [], []
        for item in paired:
            if not isinstance(item, dict) or set(item) != {"scene_seed", "keys"}:
                raise ValueError("Invalid paired-scene key record")
            if (type(item["scene_seed"]) is not int or not isinstance(item["keys"], list)
                    or len(item["keys"]) < 2 or any(type(k) is not int for k in item["keys"])):
                raise ValueError("Invalid paired-scene keys")
            paired_scenes.append(item["scene_seed"])
            flattened.extend(item["keys"])
        if paired_scenes != scenes or flattened != keys:
            raise ValueError("Paired-scene keys or scene order mismatch")
    for name in ("wall_seconds", "cpu_seconds"):
        value = evidence.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("Calibration time measurements must be positive and finite")
    if not isinstance(evidence.get("bound_method"), str) or not evidence["bound_method"].strip():
        raise ValueError("Calibration bound method must be described")
    alpha_reference, alpha_conformal = evidence.get("alpha_reference"), evidence.get("alpha_conformal")
    if alpha_reference is not None or alpha_conformal is not None:
        if (isinstance(alpha_reference, bool) or isinstance(alpha_conformal, bool)
                or not isinstance(alpha_reference, (int, float)) or not isinstance(alpha_conformal, (int, float))
                or not 0 < alpha_reference < 1 or not 0 < alpha_conformal < 1
                or alpha_reference + alpha_conformal + spec["delta"] >= 1):
            raise ValueError("Invalid declared combined calibration and decision failure budget")
        combined = alpha_reference + alpha_conformal + spec["delta"]
    else:
        combined = None
    return {"episodes": episodes, "steps": steps, "wall_seconds": evidence["wall_seconds"],
            "cpu_seconds": evidence["cpu_seconds"], "evidence": str(path),
            "evidence_sha256": declaration["sha256"],
            "catalogue_fingerprint": fingerprint,
            "paired_catalogue_size": evidence.get("catalogue_size") if any(n > 1 for n in usage) else None,
            "cost_complete": False, "calibration_bound_verified": False,
            "declared_alpha_reference": alpha_reference, "declared_alpha_conformal": alpha_conformal,
            "declared_combined_failure_budget": combined,
            "scope": "independence uses caller-declared complete reference keys; statistical validity and GPU/children not established"}


def fixed_design_radii(counts, delta):
    """Simultaneous Hoeffding radii used by the fixed-design worker.

    These radii are conditional on normalized observations in [0, 1] and the
    assumed episode model. The cap at 1 follows from the same support. This
    helper does not establish those assumptions or a deployment guarantee.
    """
    if (not isinstance(counts, (list, tuple)) or not counts
            or any(type(n) is not int or n < 1 for n in counts)
            or isinstance(delta, bool) or not isinstance(delta, (int, float))
            or not math.isfinite(delta) or not 0 < delta < 1):
        raise ValueError("Positive integer counts and delta in (0,1) are required")
    ratio = 2 * len(counts) / delta
    if not math.isfinite(ratio):
        raise ValueError("The Hoeffding risk ratio exceeds floating-point range")
    return [min(1., math.sqrt(math.log(ratio) / (2 * count)))
            for count in counts]


def _worker_runner(name, design, counts, eta, delta, *, compact_support=False):
    from cora.benchmarks.methods import run_method
    from .full_budget_evaluation import fixed_cora_runner
    # Union bound for means on [0,1]. Keys must be independent within each
    # organization; common random numbers across organizations are allowed.
    if len(design) != len(counts):
        raise ValueError("The fixed design and count lengths must match")
    radii = fixed_design_radii(counts, delta)
    if name == "cora":
        if compact_support:
            return fixed_cora_runner(design, counts, radii, eta, compact_support=True), {}
        return fixed_cora_runner(design, counts, radii, eta), {}
    if name == "status_quo":
        return lambda public, query, budgets, seed, config: ([{
            "budget": budgets[0], "selected_index": public.noop}], []), {}
    if name in ("best_observed_mean", "best_observed_lcb"):
        def best(public, query, budgets, seed, config):
            step, means = 0, []
            for index, count in zip(design, counts):
                observations = [query(index, step + j) for j in range(count)]
                step += count
                means.append(sum(observations) / count)
            base = design.index(public.noop)
            scores = [0. if index == public.noop else mean - means[base] - public.costs[index]
                      - (radii[i] + radii[base] if name == "best_observed_lcb" else 0.)
                      for i, (index, mean) in enumerate(zip(design, means))]
            best_score = max(scores)
            chosen = public.noop if scores[base] >= best_score - 1e-10 else design[scores.index(best_score)]
            return [{"budget": budgets[0], "selected_index": chosen}], []
        return best, {}
    if name == "alieva_single_phase":
        from cora.benchmarks.alieva import run_alieva
        return run_alieva, {"alieva_mode": "single_phase_transductive"}
    configs = {"ridge": .01, "diagnostic_scale": 1.,
               "validation_noise_proxy": .5, "rage_delta": delta,
               "rage_rounding_factor": 10., "rage_known_cost_offsets": True}
    return lambda public, query, budgets, seed, config: run_method(
        name, public, query, budgets, seed, config), configs


def execute(spec, output):
    """Run one method; called from a fresh process, never an evaluator oracle."""
    import jax
    import numpy as np
    from .full_budget_evaluation import run_budgeted_scene
    from .full_budget_pilot_protocol import episode_keys
    from .physical import NativeAdapter
    from .prospective_brasier import fixed_experiments
    from cora.benchmarks.resource_accounting import DataBudget

    validate_spec(spec)
    calibration = _calibration(spec)
    domain, context, seed = spec["domain"], spec["context"], spec["seed"]
    horizon = spec["horizon"]
    limits = spec["total_data_budget"]
    remaining = max(0, min(limits["episodes"] - calibration["episodes"],
                           (limits["steps"] - calibration["steps"]) // horizon))
    # The archived-scene interface requires at least one requested observation,
    # while rank-based selectors require two. The ledger still refuses any call
    # over the true remaining budget and records a failed fallback if needed.
    budget = max(2, remaining)
    setup_wall, setup_cpu = time.perf_counter(), time.process_time()
    profile = {"domain": domain, "context": context,
               "controller": "current" if domain == "jaxnav" else "scripted_fixed"}
    config = {"gamma": .99 if domain == "jaxnav" else 1.,
              "horizon": {domain: horizon}, "edit_cost": .01 if domain == "jaxnav" else .25,
              "chunk_steps": horizon}
    adapter = NativeAdapter(profile, config, seed)
    native_identity = native_execution_identity(adapter)
    if spec["method"] == "cora" and spec["preparation"]["calibration"]["status"] == "not_used":
        # The support-only bound eta=1/2 uses the constant predictor 1/2.
        # A near-constant column does not establish that this predictor is in
        # the exact model; requiring an explicit intercept is conservative.
        features = np.asarray(adapter.features, dtype=float)
        if (features.ndim != 2 or features.shape[0] != len(adapter.states)
                or not features.size or not np.isfinite(features).all()
                or not np.any(np.all(features == 1., axis=0))):
            raise ValueError("Uncalibrated CORA requires an exact intercept column")
    if "catalogue_fingerprint" in calibration:
        if catalogue_fingerprint(adapter) != calibration["catalogue_fingerprint"]:
            raise ValueError("Calibration catalogue or feature matrix differs from the native adapter")
        if (calibration["paired_catalogue_size"] is not None
                and calibration["paired_catalogue_size"] != len(adapter.states)):
            raise ValueError("Calibration paired catalogue size differs from the native adapter")
        # NativeAdapter.record uses (raw - low)/(high - low); the validity of
        # the physical support itself remains an assumption requiring evidence.
        if (not math.isfinite(float(adapter.low)) or not math.isfinite(float(adapter.high))
                or not adapter.low < adapter.high):
            raise ValueError("Invalid native normalization support")
    n = len(adapter.states)
    hidden = set() if spec["access"] == "full" else set(
        [i for i in range(n) if i != adapter.baseline][-2:])
    accessible = [i for i in range(n) if i not in hidden]
    if spec["method"] in ("cora", "best_observed_mean", "best_observed_lcb"):
        design = fixed_experiments(adapter.features, int(adapter.baseline), accessible,
                                   min(budget, len(accessible)))
    else:
        # A neutral placeholder is needed by archived-scene metadata only.
        # Adaptive baselines and the status quo must not pay CORA's rank design.
        design = [int(adapter.baseline), next(i for i in accessible if i != adapter.baseline)]
    base_count, remainder = divmod(budget, len(design))
    counts = [base_count + (i < remainder) for i in range(len(design))]
    metadata = {"horizon": horizon}
    if domain == "jaxnav":
        metadata["prefix"] = budget
        experiments = [i for i, count in zip(design, counts) for _ in range(count)]
    else:
        metadata.update(budget=budget, observation_counts=counts)
        experiments = design
    scene = {"domain": domain, "context": context, "scene_seed": seed,
             "features": adapter.features.tolist(), "costs": adapter.costs.tolist(),
             "baseline": int(adapter.baseline), "accessible": accessible,
             "targets": list(adapter.targets), "experiments": experiments, "metadata": metadata}
    if spec.get("compact_support", False):
        runner, method_config = _worker_runner(spec["method"], design, counts, spec["structural_bound"],
                                                spec["delta"], compact_support=True)
    else:
        runner, method_config = _worker_runner(spec["method"], design, counts, spec["structural_bound"], spec["delta"])
    setup = {"wall_seconds": time.perf_counter() - setup_wall,
             "cpu_seconds": time.process_time() - setup_cpu}
    keys = episode_keys(seed, domain, "decision", budget)
    if len(set(keys)) != len(keys):
        raise ValueError("Decision key collision")
    observation_times = []
    def observe(index, step):
        start = time.perf_counter()
        try:
            value, _ = adapter.record(output / ("query_%04d" % step), int(index),
                                      jax.random.PRNGKey(np.uint32(keys[step])), "decision")
            return value
        finally:
            observation_times.append(time.perf_counter() - start)
    preparation = {p: {"episodes": 0, "steps": 0} for p in ("training", "tuning", "calibration")}
    preparation["calibration"] = {key: calibration[key] for key in ("episodes", "steps")}
    result = run_budgeted_scene(scene, runner, observe, seed=3, config=method_config,
        budget=DataBudget(**spec["total_data_budget"]), decision_queries=budget,
        steps_per_episode=horizon, preparation=preparation)
    if calibration["episodes"] > 0:
        result["resources"]["calibration_cost_complete"] = False
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"selection": result["selection"], "resources": result["resources"],
            "native_execution_identity": native_identity,
            "setup": setup, "process_cpu_seconds": time.process_time(),
            "process_peak_rss_bytes": int(rss * 1024 if sys.platform.startswith("linux") else rss),
            "gpu_seconds": None, "children_cpu_seconds": None,
            "resource_scope": "one fresh process, CPU and peak RSS include imports; GPU and children unmeasured",
            "compilation_scope": "first-use compilation occurs during decision if not performed in setup",
            "guarantee_scope": "conditional proposal; external adaptations do not inherit published guarantees",
            "adoption_authorized": False, "calibration_bound_verified": False,
            "declared_risk_scope": "failure-budget sum only; evidence and hypotheses not independently verified",
            "preparation_scope": "not_used is a caller attestation, not proof; calibration validity is not verified",
            "calibration_cost": calibration,
            "available_decision_episodes": remaining,
            "known_cpu_seconds_including_calibration": time.process_time() + calibration["cpu_seconds"],
            "known_cpu_scope": "sum of method process CPU and attested calibration CPU; GPU and children unmeasured; no CPU limit imposed",
            "observation_wall_seconds_including_trace_io": sum(observation_times),
            "observation_scope": "native simulation, first-use compilation and trace serialization combined; not pure simulation time",
            "preparation_declarations": spec["preparation"], "decision_design": design,
            "decision_counts": counts, "access": spec["access"]}

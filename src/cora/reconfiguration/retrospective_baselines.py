"""Guarded, post-hoc selectors for the archived prospective CORA scenes.

Selectors receive public metadata and observations from a budgeted callback.
Reference values are used only by ``evaluate_selection`` after selection.  The
original artifacts remain read-only and the returned records are not a new
prospective experiment or a certification of a baseline's guarantees.
"""
from __future__ import annotations

import hashlib
import numbers
import resource
import sys
import time

import numpy as np

from cora.benchmarks.problems import PublicProblem


def _index(value, count, label):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{label} must be an integer")
    value = int(value)
    if not 0 <= value < count:
        raise ValueError(f"{label} is outside the catalogue")
    return value


def public_from_scene(scene):
    """Construct the selector-facing problem, excluding returns and references."""
    features = np.asarray(scene["features"], dtype=float)
    costs = np.asarray(scene["costs"], dtype=float)
    if features.ndim != 2 or not features.shape[0] or costs.shape != (len(features),):
        raise ValueError("Invalid features or cost dimensions")
    if not np.isfinite(features).all() or not np.isfinite(costs).all() or np.any(costs < 0):
        raise ValueError("Public features and costs must be finite and costs nonnegative")
    n = len(features)
    baseline = _index(scene["baseline"], n, "baseline")
    if costs[baseline] != 0:
        raise ValueError("Status quo must have zero change cost")
    # PublicProblem.noop identifies the zero row, but its order is not fixed.
    bits = np.zeros((n, max(0, n - 1)), dtype=int)
    for col, idx in enumerate(i for i in range(n) if i != baseline):
        bits[idx, col] = 1
    accessible = tuple(_index(i, n, "accessible index") for i in scene["accessible"])
    targets = tuple(_index(i, n, "target index") for i in scene["targets"])
    if baseline not in accessible or baseline not in targets:
        raise ValueError("Status quo must be accessible and a deployment target")
    if len(set(accessible)) != len(accessible) or len(set(targets)) != len(targets):
        raise ValueError("Public pools cannot contain duplicate indices")
    valid = np.ones(n, dtype=bool)
    bits.flags.writeable = False
    costs = costs.copy()
    costs.flags.writeable = False
    valid.flags.writeable = False
    return PublicProblem(str(scene["domain"]), bits, costs, valid, ((),), 0.,
                         "archived-fixed-controller", design=features,
                         experiment_indices=accessible, decision_indices=targets)


def budget_from_scene(scene):
    """Extract the archived per-decision episode budget, not preparation costs."""
    meta = scene["metadata"]
    domain = scene["domain"]
    if domain == "jaxnav":
        budget = meta["prefix"]
        if len(scene["experiments"]) != budget:
            raise ValueError("JaxNav probe count differs from the archived budget")
    elif domain == "brasier":
        budget = meta["budget"]
        counts = meta["observation_counts"]
        if len(counts) != len(scene["experiments"]) or any(type(x) is not int or x < 1 for x in counts) or sum(counts) != budget:
            raise ValueError("BRASIER observation counts differ from the archived budget")
    else:
        raise ValueError("Unsupported simulator")
    if type(budget) is not int or budget < 1:
        raise ValueError("Budget must be a positive integer")
    return budget


def jaxnav_observer(scene):
    """Obtain a deterministic source; the runner supplies the access guard.

    This is a cached replay, not a measurement of online simulation time.
    """
    if scene["domain"] != "jaxnav":
        raise ValueError("A JaxNav scene is required")
    values = np.array(scene["reference_means"], dtype=float, copy=True)
    if values.shape != (len(scene["features"]),) or not np.isfinite(values).all():
        raise ValueError("Invalid deterministic catalogue")
    def observe(index, step):
        return float(values[index])
    return observe


def fresh_brasier_keys(scene, run_seed, count):
    """Generate reproducible decision keys disjoint from all archived partitions.

    One key per global observation step supports paired methods with identical
    ``run_seed``. The caller must not include algorithm identity in that seed if
    common random numbers are intended.
    """
    if scene["domain"] != "brasier" or scene["context"] not in ("forecast_day", "open_season"):
        raise ValueError("A known BRASIER context is required")
    if type(run_seed) is not int or run_seed < 0 or type(count) is not int or count < 0:
        raise ValueError("Invalid run seed or key count")
    old = set()
    for values in scene["seeds"].values():
        if not isinstance(values, list) or any(type(x) is not int or not 0 <= x < 2**32 for x in values):
            raise ValueError("Invalid archived episode keys")
        old.update(values)
    keys = []
    for step in range(count):
        payload = f"cora-retrospective-v1/{scene['context']}/{scene['scene_seed']}/{run_seed}/{step}".encode()
        key = int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")
        if key in old or key in keys:
            raise ValueError("Fresh episode key collision with archived or generated keys")
        keys.append(key)
    return keys


def fresh_brasier_observer(scene, run_seed, budget):
    """Create a fresh-episode source on the archived territory and controller.

    Access and per-method budget are enforced by ``run_selector``. All generated
    keys are checked against the archive before any episode is executed.
    """
    keys = fresh_brasier_keys(scene, run_seed, budget)
    import jax
    import jax.numpy as jnp
    from .physical import NativeAdapter, load_brasier

    load_brasier()
    from brasier.organization import make_evaluator
    meta = scene["metadata"]
    horizon = int(meta["horizon"])
    if horizon < 1 or float(meta["gamma"]) != 1.:
        raise ValueError("BRASIER replay requires a positive horizon and gamma one")
    profile = {"domain": "brasier", "context": scene["context"], "controller": "scripted_fixed"}
    config = {"gamma": 1., "horizon": {"brasier": horizon},
              "edit_cost": float(meta["edit_cost_raw"]), "chunk_steps": horizon}
    adapter = NativeAdapter(profile, config, int(scene["scene_seed"]))
    if [list(x) for x in adapter.states] != scene["states"]:
        raise ValueError("Archived BRASIER organizations do not match the fixed controller")
    if int(adapter.baseline) != int(scene["baseline"]):
        raise ValueError("Archived BRASIER status quo differs from the adapter")
    if not np.allclose(adapter.features, np.asarray(scene["features"], float), rtol=0, atol=1e-12):
        raise ValueError("Archived BRASIER features do not match the adapter")
    if not np.allclose(adapter.costs, np.asarray(scene["costs"], float), rtol=1e-10, atol=1e-12):
        raise ValueError("Archived BRASIER costs do not match the adapter")
    if not np.allclose([adapter.low, adapter.high], meta["return_range"], rtol=1e-10, atol=1e-8):
        raise ValueError("Archived BRASIER reward range differs from the adapter")
    evaluator = make_evaluator(adapter.env, policy=adapter.policy, steps=horizon)
    def observe(index, step):
        key = jax.random.PRNGKey(np.uint32(keys[step]))
        result = evaluator(adapter.assignments[[index]], jnp.asarray([key]), chunk=1, key_chunk=1)
        raw = np.asarray(result["return"], dtype=float)
        if raw.shape != (1, 1):
            raise ValueError("BRASIER evaluator returned an unexpected shape")
        value = float((raw[0, 0] - adapter.low) / (adapter.high - adapter.low))
        if not np.isfinite(value) or not -1e-7 <= value <= 1 + 1e-7:
            raise ValueError("BRASIER return is outside the declared support")
        return value
    return observe


def run_selector(scene, runner, observer, *, seed, config, budget=None):
    """Run one public-problem selector with access, order and budget enforced.

    ``runner`` has the established signature ``(public, observe, budgets, seed,
    config) -> (decisions, logs)``. A failure is retained, selects the status quo,
    and never turns into a completed method result silently. The selector receives
    no scene object, reference values, or CORA decision.
    """
    public = public_from_scene(scene)
    archived_budget = budget_from_scene(scene)
    if budget is None:
        budget = archived_budget
    if type(budget) is not int or not 1 <= budget <= archived_budget:
        raise ValueError("Budget must be positive and no larger than the archived decision budget")
    if type(seed) is not int or seed < 0:
        raise ValueError("An explicit nonnegative algorithm seed is required")
    allowed = frozenset(public.experiment_indices)
    targets = frozenset(public.decision_indices)
    queries = []
    def query(index, step):
        index = _index(index, len(public.bits), "observation index")
        if index not in allowed:
            raise ValueError("Observation is not experimentally accessible")
        if type(step) is not int or step != len(queries):
            raise ValueError("Observation steps must be consecutive")
        if len(queries) >= budget:
            raise ValueError("Observation budget exceeded")
        value = float(observer(index, step))
        if not np.isfinite(value):
            raise ValueError("Observation must be finite")
        queries.append({"index": index, "step": step, "value": value})
        return value
    start, cpu = time.perf_counter(), time.process_time()
    status, exception_type, message = "ok", None, None
    decision = None
    try:
        decisions, _ = runner(public, query, [budget], seed, dict(config))
        if not isinstance(decisions, (list, tuple)) or len(decisions) != 1 or not isinstance(decisions[0], dict):
            raise ValueError("Selector must return exactly one decision")
        decision = decisions[0]
        if decision.get("budget") != budget:
            raise ValueError("Selector returned an inconsistent budget")
        selected = _index(decision["selected_index"], len(public.bits), "selected index")
        if selected not in targets:
            raise ValueError("Selected organization is not a deployment target")
    except Exception as error:
        status = "failed"
        exception_type = type(error).__name__
        message = str(error)
        selected = public.noop
        decision = None
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB; macOS reports bytes. This is the process-wide high-water
    # mark, not a per-method measurement when several selectors share a process.
    if sys.platform == "darwin":
        peak_rss = (peak_rss + 1023) // 1024
    return {"status": status, "selected_index": selected, "budget": budget,
            "queries": queries, "exception_type": exception_type, "message": message,
            "wall_seconds": time.perf_counter() - start, "cpu_seconds": time.process_time() - cpu,
            "process_peak_rss_kib": int(peak_rss),
            "memory_scope": "process-wide high-water mark, includes prior work in this process",
            "certificate": False, "decision": decision}


def evaluate_selection(scene, selected, cora_selected):
    """Evaluate two fixed choices against a private, finite reference bank.

    BRASIER references are Monte-Carlo estimates; their supplied simultaneous
    radii give a conservative bound on each paired gain difference. They do not
    prove the model-error assumption or physical safety.
    """
    refs = np.asarray(scene["reference_means"], dtype=float)
    costs = np.asarray(scene["costs"], dtype=float)
    n = len(costs)
    if refs.shape != (n,) or not np.isfinite(refs).all() or not np.isfinite(costs).all():
        raise ValueError("One finite reference and cost is required for every organization")
    selected = _index(selected, n, "selected index")
    cora_selected = _index(cora_selected, n, "CORA selected index")
    baseline = _index(scene["baseline"], n, "baseline")
    targets = tuple(_index(i, n, "target index") for i in scene["targets"])
    if not targets or selected not in targets or cora_selected not in targets or baseline not in targets:
        raise ValueError("Selections and status quo must be valid deployment targets")
    radii = np.asarray(scene["metadata"]["reference_radii"], dtype=float)
    if radii.shape != (n,) or not np.isfinite(radii).all() or np.any(radii < 0):
        raise ValueError("One finite nonnegative reference radius is required per organization")
    net = refs - costs
    oracle = float(np.max(net[list(targets)]))
    baseline_net = float(net[baseline])
    gap = float(net[selected] - net[cora_selected])
    # r+r is conservative even when selections coincide; in that case the
    # paired difference is identically zero by cancellation.
    gap_radius = 0. if selected == cora_selected else float(radii[selected] + radii[cora_selected])
    return {"selected_gain": float(net[selected] - baseline_net),
            "selected_regret": float(oracle - net[selected]),
            "cora_gain": float(net[cora_selected] - baseline_net),
            "cora_regret": float(oracle - net[cora_selected]),
            "cora_minus_baseline_regret": gap,
            "paired_reference_radius": gap_radius,
            "reference_kind": scene["metadata"].get("reference_kind", "finite Monte Carlo reference")}

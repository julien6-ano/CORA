"""Budgeted selectors over JaxNav or BRASIER scene adapters.

This module wraps existing selectors without modifying frozen analyses. The
caller owns independent preparation and reference acquisition and must supply
their real costs. No fairness or certification follows merely from this wrapper.
"""
from __future__ import annotations

from cora.benchmarks.resource_accounting import BudgetExceeded, DataBudget, ResourceLedger
from .retrospective_baselines import run_selector


def fixed_cora_runner(experiments, counts, radii, structural_bound, *, compact_support=False):
    """Build the prospective CORA selector for either simulator's scene.

    Counts and statistically valid mean radii must be fixed from independent
    information before decision observations. This wrapper cannot verify the
    provenance or validity of either bound and never authorizes deployment.
    """
    import math
    import numpy as np
    from .prospective import select

    if (type(compact_support) is not bool
            or not experiments or len(experiments) != len(counts) or len(counts) != len(radii)
            or any(type(i) is not int or i < 0 for i in experiments)
            or len(set(experiments)) != len(experiments)
            or any(type(n) is not int or n < 1 for n in counts)
            or any(not math.isfinite(float(r)) or float(r) < 0 for r in radii)
            or not math.isfinite(float(structural_bound)) or structural_bound < 0):
        raise ValueError("Invalid fixed design or bounds")
    experiments, counts, radii = list(experiments), list(counts), list(radii)

    def run(public, observe, budgets, seed, config):
        if len(budgets) != 1 or sum(counts) != budgets[0]:
            raise ValueError("Fixed design must match the decision budget")
        if public.noop not in experiments:
            raise ValueError("The fixed design must include the status quo")
        allowed, targets = public.pools(config)
        if not set(experiments).issubset(set(allowed)):
            raise ValueError("The fixed design includes an inaccessible organization")
        step = 0
        means = []
        for index, count in zip(experiments, counts):
            values = []
            for _ in range(count):
                values.append(float(observe(index, step)))
                step += 1
            means.append(float(np.mean(values)))
        selection = select(public.features, experiments, means, radii, public.costs,
                           float(structural_bound), public.noop, list(targets),
                           compact_support=compact_support)
        return [{"budget": budgets[0], "selected_index": selection["methods"]["cora"],
                 "model_status": selection["model_status"],
                 "compact_support": compact_support,
                 "adoption_authorized": False}], []
    return run


def run_budgeted_scene(scene, runner, observer, *, seed, config, budget,
                       decision_queries, steps_per_episode, preparation,
                       reference_episodes=0, reference_steps=0):
    """Evaluate one selector on a scene with explicitly declared prior costs.

    ``preparation`` must give training, tuning and calibration episode/step
    counts, even when zero. Reference episodes are tracked separately and are
    never exposed to the selector. ``observer`` must supply one environment
    episode per invocation; cached JaxNav values are a replay and cannot measure
    real simulation latency. This helper measures only the selector and observer
    in the current process, not past preparation or GPU work. The underlying
    archived-scene runner caps decision queries at the archived budget.
    """
    if scene.get("domain") not in ("jaxnav", "brasier"):
        raise ValueError("Only JaxNav and BRASIER scene adapters are supported")
    horizon = scene.get("metadata", {}).get("horizon")
    if type(horizon) is not int or horizon < 1:
        raise ValueError("Scene metadata must contain a verified positive horizon")
    if type(steps_per_episode) is not int or steps_per_episode != horizon:
        raise ValueError("Episode step charge must equal the verified scene horizon")
    required = {"training", "tuning", "calibration"}
    if not isinstance(preparation, dict) or set(preparation) != required:
        raise ValueError("Declare training, tuning and calibration costs explicitly")
    if type(decision_queries) is not int or decision_queries < 1:
        raise ValueError("decision_queries must be a positive integer")
    ledger = ResourceLedger(budget)
    ledger.charge("reference", episodes=reference_episodes, steps=reference_steps)
    for phase in sorted(required):
        costs = preparation[phase]
        if not isinstance(costs, dict) or set(costs) != {"episodes", "steps"}:
            raise ValueError(f"Declare episode and step counts for {phase}")
        try:
            ledger.charge(phase, **costs)
        except BudgetExceeded as error:
            # Keep the rejected preparation request and do not call the runner.
            # Earlier phase charges remain visible; the rejected charge is not
            # folded into consumed totals because this method never started.
            return {"selection": {"status": "failed", "selected_index": scene["baseline"],
                                  "exception_type": type(error).__name__, "message": str(error),
                                  "queries": [], "certificate": False},
                    "resources": ledger.report(),
                    "rejected_preparation": {"phase": phase, **costs},
                    "scope": "preparation exceeds budget; selector was not run"}
    guarded = ledger.wrap_observer(observer, phase="decision", steps_per_episode=steps_per_episode)
    with ledger.measure("decision") as measurement:
        selection = run_selector(scene, runner, guarded, seed=seed, config=config,
                                 budget=decision_queries)
        if selection["status"] != "ok":
            measurement["status"] = "failed"
    return {"selection": selection, "resources": ledger.report(),
            "scope": "declared preparation data; decision process measured; reference excluded from selector budget"}

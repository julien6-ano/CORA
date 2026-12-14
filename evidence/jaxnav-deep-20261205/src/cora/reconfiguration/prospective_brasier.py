"""Fresh BRASIER scenes for the prospective fixed-design evaluation.

The simulator is evaluated on fresh, partitioned episode keys.  A separate
reference bank is evaluation-only: it is not an exact value function and must
never be handed to the decision procedure.  Return and costs are normalised
using NativeAdapter's conservative support.  This module uses undiscounted
returns (gamma=1), as produced by BRASIER's vectorised native evaluator.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .physical import NativeAdapter, hoeffding_radius, load_brasier

FORMAT = "cora-prospective-scene-v1"
PARTITIONS = ("calibration", "observations", "reference")


def partition_seeds(scene_seed: int, context: str, counts: dict[str, int]) -> dict[str, list[int]]:
    """Deterministic, domain-separated episode keys; reject collisions explicitly."""
    if type(scene_seed) is not int or scene_seed < 0 or context not in ("forecast_day", "open_season"):
        raise ValueError("A nonnegative scene seed and known BRASIER context are required")
    if set(counts) != set(PARTITIONS) or any(type(n) is not int or n < 1 for n in counts.values()):
        raise ValueError("Every partition requires a positive integer episode count")
    result = {}
    for partition in PARTITIONS:
        result[partition] = [int.from_bytes(hashlib.sha256(
            f"cora-prospective-v1/brasier/{context}/{scene_seed}/{partition}/{i}".encode()
        ).digest()[:4], "big") for i in range(counts[partition])]
    all_seeds = sum(result.values(), [])
    if len(set(all_seeds)) != len(all_seeds):
        raise ValueError("Episode key collision; use a different scene seed")
    return result


def fixed_experiments(features, baseline: int, accessible, count: int) -> list[int]:
    """Public fixed order: baseline, independent rows, then remaining rows."""
    x = np.asarray(features, dtype=float)
    indices = sorted(map(int, accessible))
    if len(set(indices)) != len(indices) or baseline not in indices:
        raise ValueError("Accessible indices must be unique and include the baseline")
    if type(count) is not int or not 1 <= count <= len(indices):
        raise ValueError("Experiment count exceeds the accessible catalogue")
    selected = [baseline]
    rank = np.linalg.matrix_rank(x[selected])
    for i in indices:
        if i == baseline:
            continue
        candidate_rank = np.linalg.matrix_rank(x[selected + [i]])
        if candidate_rank > rank:
            selected.append(i)
            rank = candidate_rank
    selected += [i for i in indices if i not in selected]
    return selected[:count]


def build_scene(context: str, scene_seed: int, *, access: str = "restricted",
                experiment_count: int = 11, observation_repetitions: int = 16,
                calibration_repetitions: int = 4, reference_repetitions: int = 128,
                horizon: int = 120, edit_cost: float = 0.25, structural_bound: float = 1.0,
                delta: float = 0.05, chunk: int = 1) -> tuple[dict, dict]:
    """Simulate one territory and return (scene JSON payload, raw banks).

    Structural error is declared beforehand on the normalised scale; it is not
    estimated using this scene's reference bank. H3 remains an assumption.
    Experiment totals count every sampled organization-episode pair. Calibration
    and exhaustive reference costs are reported separately.
    """
    import jax
    import jax.numpy as jnp
    load_brasier()
    from brasier.organization import make_evaluator

    if access not in ("full", "restricted") or type(horizon) is not int or horizon < 1:
        raise ValueError("Valid access and positive horizon required")
    if not np.isfinite(edit_cost) or edit_cost < 0 or not np.isfinite(structural_bound) or structural_bound < 0:
        raise ValueError("Costs and structural bound must be finite and nonnegative")
    if not 0 < delta < 1 or type(chunk) is not int or chunk < 1:
        raise ValueError("Valid delta and chunk required")
    seeds = partition_seeds(scene_seed, context, {"calibration": calibration_repetitions,
        "observations": observation_repetitions, "reference": reference_repetitions})
    profile = {"domain": "brasier", "context": context, "controller": "scripted_fixed"}
    config = {"gamma": 1., "horizon": {"brasier": horizon}, "edit_cost": edit_cost, "chunk_steps": horizon}
    adapter = NativeAdapter(profile, config, scene_seed)
    public = adapter.public_metadata()
    # The restricted design removes two non-anchor targets before any returns
    # are observed. They stay valid reachable deployment targets.
    hidden_states = {(1, 1), (2, 2)} if access == "restricted" else set()
    accessible = [i for i, state in enumerate(adapter.states) if state not in hidden_states]
    experiments = fixed_experiments(adapter.features, adapter.baseline, accessible, experiment_count)
    evaluator = make_evaluator(adapter.env, policy=adapter.policy, steps=horizon)
    selections = {"calibration": accessible, "observations": experiments,
                  "reference": list(range(len(adapter.states)))}
    raw = {}
    for partition in PARTITIONS:
        ids = selections[partition]
        keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds[partition], dtype=jnp.uint32))
        # key_chunk=1 avoids requiring powers of two or padded random keys.
        values = evaluator(adapter.assignments[ids], keys, chunk=chunk, key_chunk=1)
        ret = np.asarray(values["return"], dtype=float)
        normalised = (ret - adapter.low) / (adapter.high - adapter.low)
        if not np.isfinite(normalised).all() or np.any((normalised < -1e-7) | (normalised > 1+1e-7)):
            raise ValueError("Observed return outside the derived support; refusing to clip")
        raw[partition + "_indices"] = np.asarray(ids, dtype=np.int32)
        for name, value in values.items():
            raw[partition + "_" + name] = np.asarray(value)
        raw[partition + "_normalized_return"] = normalised
    observed = raw["observations_normalized_return"]
    reference = raw["reference_normalized_return"]
    rho = hoeffding_radius(0., 1., observation_repetitions, delta / len(experiments))
    ref_rho = hoeffding_radius(0., 1., reference_repetitions, delta / len(adapter.states))
    costs = [float(x) if np.isfinite(x) else None for x in adapter.costs]
    payload = {"format": FORMAT, "domain": "brasier", "context": context, "scene_seed": scene_seed,
        "states": [[int(v) for v in state] for state in adapter.states], "features": adapter.features.tolist(),
        "baseline": int(adapter.baseline), "accessible": accessible,
        "targets": list(adapter.targets), "costs": costs, "experiments": experiments,
        "means": observed.mean(axis=1).tolist(), "radii": [rho]*len(experiments),
        "structural_bound": structural_bound, "reference_means": reference.mean(axis=1).tolist(),
        "assumptions": {"H1": "not_tested: final organization installed atomically before continuation",
            "H2": "declared: shortest paths over admissible block changes, costs charged before continuation",
            "H3": "assumed: residual bound supplied before evaluation, not established by this scene",
            "H4": "conditional: Hoeffding radius from derived bounded simulator return; formal floating-point proof unavailable",
            "H5": "fixed before outcomes: accessible set, experiments, counts and contrast weights"},
        "seeds": {"development": [], **seeds},
        "metadata": {"access": access, "horizon": horizon, "gamma": 1., "edit_cost_raw": edit_cost,
            "prefix": len(experiments), "budget": len(experiments)*observation_repetitions,
            "observation_counts": [observation_repetitions]*len(experiments),
            "value_transform": public["value_transform"], "return_range": public["return_range"],
            "bound_provenance": public["bound_provenance"], "organization_view": public["organization_view"],
            "edges": public["edges"], "deployment_plans": adapter.routes["plans"],
            "simulator_semantics": "scripted controllers, final assignment installed atomically; graph edges not executed",
            "reference_role": "independent finite Monte Carlo means, never exact ground truth or selection input",
            "reference_radii": [ref_rho]*len(adapter.states), "delta_observation": delta,
            "delta_reference": delta, "common_random_numbers_across_organizations": True,
            "episode_counts": {p: len(selections[p])*len(seeds[p]) for p in PARTITIONS},
            "calibration_role": "separate raw diagnostic only; not used to fit structural bound",
            "historical_brasier_data_reused": False}}
    return payload, raw


def write_scene(folder: str | Path, payload: dict, raw: dict) -> None:
    """Write new artifacts once; reject an existing directory to avoid mixing runs."""
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(path / "raw_banks.npz", **raw)
    sha = hashlib.sha256((path / "raw_banks.npz").read_bytes()).hexdigest()
    payload["metadata"]["raw_banks_sha256"] = sha
    (path / "scene.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")

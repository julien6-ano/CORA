"""Applying CORA to BRASIER.

This module is the glue between the BRASIER simulator and CORA's own decision
procedure (``cora.server.discovery.decide``), which is used unchanged:

1. **Organizational problem.** A :class:`Scenario` fixes a territory, a fleet
   (heterogeneous capacities), a risk forecast (wind, ignition hot-spots) and a
   MOISE+-like specification (:func:`brasier.organization.triads`). Its
   admissible catalogue is encoded as a CORA ``PublicProblem`` whose public
   value features are CORA's reference-coded block states
   (``OrganizationValueSpace``): one block per group (North / South triad).
   Known edit costs count changed commitments relative to the status quo.

2. **Continuation value.** The value of an organization is the expected team
   return when the scripted, *fixed* controllers execute the episode under it.
   Episodes are simulated once into an outcome *bank* (``[K, N]`` returns,
   common random numbers across organizations); every procedure then draws
   fresh, never-reused episodes from the bank (method-private sampling without
   replacement), which is equivalent to running the simulator on demand.
   A separate, larger *truth* bank defines the reference values used only for
   evaluation (regret, prediction error); procedures never see it.

3. **Procedures** (all receive the same total episode budget B, half of which
   goes to CORA's candidate-vs-status-quo confirmation):
   ``active`` (CORA's cost-aware active acquisition), ``uniform`` (matched
   uniform allocation over the anchors) and ``rage`` (RAGE, author code bridge),
   each ``plain`` or with CORA's fixed-design falsification ``audit``; plus the
   published ``sequential_halving`` and ``od_linbai`` discovery baselines and
   ``no_op`` (keep the status quo).

Assumptions inherited from CORA and made explicit here: the noise proxy sigma
is estimated on a separate calibration bank and then treated as known; the
causal-block factorization is *supplied*, not certified; non-rejection by the
audit is not a certificate.
"""
from dataclasses import dataclass, field, replace

import jax
import numpy as np

from brasier import mapgen
from brasier import organization as O
from brasier.env import Brasier, EnvConfig


@dataclass(frozen=True)
class Scenario:
    name: str
    territory_seed: int = 3
    env: dict = field(default_factory=dict)  # EnvConfig overrides
    edit_cost: float = 0.25                 # per changed commitment, return units
    description: str = ""


SCENARIOS = {
    "forecast_day": Scenario(
        "forecast_day", 3,
        dict(n_firefighters=2, drone_energy_scale=(1.0, 0.4, 1.0, 0.4), resample_ignitions=True,
             ignition_hotspots=((17, 3, 4), (10, 28, 4)), wind_dir=7, wind_strength=1.0),
        description="Pre-positioning for a high-risk day: SE wind forecast, two risk areas "
                    "(western forest, eastern wheat fields); heterogeneous drone batteries."),
    "open_season": Scenario(
        "open_season", 3,
        dict(n_firefighters=2, drone_energy_scale=(1.0, 0.4, 1.0, 0.4), resample_ignitions=True),
        description="Same territory and fleet, but ignitions and wind drawn at random over the season."),
}


@dataclass
class Problem:
    scenario: Scenario
    env: Brasier
    spec: O.OrgSpec
    catalogue: np.ndarray    # [K, D+F] assignment vectors
    space: object            # cora OrganizationValueSpace
    public: object           # cora PublicProblem
    baseline: int


def build(scenario: Scenario, noise_scale=1.0) -> Problem:
    from cora.benchmarks.problems import PublicProblem
    from cora.organization_value_space import OrganizationValueSpace
    cfg = EnvConfig(**scenario.env)
    pool = jax.tree.map(lambda x: x[None], mapgen.generate(jax.random.PRNGKey(scenario.territory_seed), cfg.map))
    env = Brasier(cfg, map_pool=pool)
    spec = O.triads(env, scenario.edit_cost)
    cat = spec.catalogue()
    base = spec.baseline_index(cat)
    space = OrganizationValueSpace.from_assignments(cat, spec.blocks(), base)
    # Exactly one all-zero row (the status quo): reference-coded block indicators.
    bits = (space.features[:, 1:] > 0).astype(int)
    public = PublicProblem(f"brasier_{scenario.name}", bits, spec.costs(cat).astype(float), np.ones(len(cat), bool),
                           ((),), float(noise_scale), "brasier-scripted-v1", space.features,
                           "semantic_block_states", space.construction_metadata())
    return Problem(scenario, env, spec, cat, space, public, base)


def with_noise(problem: Problem, sigma: float) -> Problem:
    return replace(problem, public=replace(problem.public, noise_scale=float(sigma)))


def simulate_bank(problem: Problem, n, seed, chunk=6):
    """Per-organization episode returns [K, n] (and final metrics), common random numbers."""
    ev = O.make_evaluator(problem.env)
    keys = jax.random.split(jax.random.PRNGKey(seed), n)
    return ev(problem.catalogue, keys, chunk=chunk)


class BankObserver:
    """CORA observation oracle backed by pre-simulated episodes, no reuse within a procedure."""

    def __init__(self, bank, seed):
        self.bank = np.asarray(bank)
        self.rng = np.random.default_rng(seed)
        self.order = [self.rng.permutation(self.bank.shape[1]) for _ in range(len(self.bank))]
        self.used = np.zeros(len(self.bank), int)
        self.log = []

    def __call__(self, index, stream=None, phase="discovery"):
        k = self.used[index]
        if k >= self.bank.shape[1]:
            raise RuntimeError("outcome bank exhausted for organization %d" % index)
        self.used[index] += 1
        y = float(self.bank[index, self.order[index][k]])
        self.log.append((int(index), phase, y))
        return y


def decide(problem: Problem, bank, method, budget, seed):
    """Runs CORA's unchanged decision procedure with BRASIER episodes as observations."""
    from cora.server import discovery as D
    D.DISCOVERY.setdefault("sh", "sequential_halving")
    D.DISCOVERY.setdefault("odlinbai", "od_linbai")
    obs = BankObserver(bank, seed)
    result = D.decide(problem.public, obs, budget, seed, method, {"delta": 0.05, "audit_delta": 0.01})
    result["episodes"] = len(obs.log)
    return result


def evaluate_decision(problem: Problem, result, truth):
    """Regret and prediction diagnostics against the hidden truth bank means."""
    v = truth - problem.public.costs                      # net value of each organization
    sel, prop = result["selected_index"], result["proposed_index"]
    out = {"selected": int(sel), "proposed": int(prop), "adopted": bool(sel != problem.baseline),
           "regret": float(v.max() - v[sel]), "proposal_regret": float(v.max() - v[prop]),
           "gain_over_status_quo": float(v[sel] - v[problem.baseline]),
           "harmful_adoption": bool(sel != problem.baseline and v[sel] < v[problem.baseline]),
           "audit_rejected": bool((result.get("audit") or {}).get("rejected", False)),
           "episodes": int(result.get("episodes", 0))}
    disc = result.get("discovery") or {}
    if disc.get("predictions") is not None:
        pred = np.asarray(disc["predictions"])
        held = np.setdiff1d(np.arange(len(truth)), problem.space.anchors)
        out["rmse_heldout"] = float(np.sqrt(np.mean((pred[held] - truth[held]) ** 2)))
        # contrasts to the status quo: what the decision actually depends on
        cp, ct = pred - pred[problem.baseline], truth - truth[problem.baseline]
        out["rmse_contrast_heldout"] = float(np.sqrt(np.mean((cp[held] - ct[held]) ** 2)))
    return out


def additivity(problem: Problem, truth):
    """How additive is the *true* value across the declared blocks? (oracle diagnostic)

    Least-squares fit of the block model on all K true values; the residual share
    measures cross-block interaction the anchor design cannot see.
    """
    x = problem.space.features
    coef, *_ = np.linalg.lstsq(x, truth, rcond=None)
    resid = truth - x @ coef
    centred = truth - truth.mean()
    anchor_pred = problem.space.predict_from_anchor_means(truth[list(problem.space.anchors)])
    return {"r2": float(1 - resid @ resid / max(centred @ centred, 1e-12)),
            "max_abs_interaction": float(np.abs(resid).max()),
            "anchor_reconstruction_rmse": float(np.sqrt(np.mean((anchor_pred - truth) ** 2))),
            "value_range": float(truth.max() - truth.min())}

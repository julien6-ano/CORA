"""CORA+CRN: CORA's procedure adapted to a replayable simulator (common random numbers).

Two changes with respect to ``cora.server.discovery.decide``, everything else
(discovery methods, value features, ridge fit, cost-aware selection, budget
split, commit-or-retain rule) is CORA's code:

1. **Shared episode streams.** The k-th episode run under *any* organization
   uses the same simulation seed (same territory draw, fire starts, wind and
   fire noise). Balanced designs therefore measure organizations on identical
   situations, and contrasts between organizations lose the common variance.
2. **Paired confirmation.** Candidate and status quo are run on the same fresh
   seeds; the one-sided bound uses the noise proxy of the *paired difference*
   (sigma_pair, calibrated on a separate bank) instead of two independent arms.

Scope: valid for planning in simulation (digital twin), where a scenario can be
replayed under two organizations; not for a single real deployment. CORA's
fixed-design residual audit assumes independent noise and is therefore not
applied in this variant.
"""
import numpy as np


def decide_crn(problem, bank, name, budget, seed, sigma, sigma_pair, delta=0.05):
    from cora.benchmarks.methods import run_method
    from cora.benchmarks.validated_selection import confirmation_bound
    from cora.server.discovery import DISCOVERY

    public = problem.public
    bank = np.asarray(bank)
    k_orgs, n_cols = bank.shape
    pairs = int(budget * .5) // 2
    discovery_budget = budget - 2 * pairs
    if pairs < 1 or discovery_budget < 1:
        raise ValueError("Budget cannot support discovery and confirmation")
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_cols)
    confirm_cols, discovery_cols = order[:pairs], order[pairs:]
    used = np.zeros(k_orgs, int)
    episodes = 0

    def sample(index, step):
        nonlocal episodes
        i = used[index]
        if i >= len(discovery_cols):
            raise RuntimeError("outcome bank exhausted")
        used[index] += 1
        episodes += 1
        return float(bank[index, discovery_cols[i]])  # same column sequence for every organization

    fit_config = {"ridge": .01, "diagnostic_scale": 1., "rage_delta": .05, "rage_rounding_factor": 10.,
                  "validation_noise_proxy": sigma}
    proposals, _ = run_method(DISCOVERY[name], public, sample, [discovery_budget], seed, fit_config)
    proposal = proposals[-1]
    candidate = int(proposal["selected_index"])
    selected, validation = public.noop, None
    if candidate != public.noop:
        diffs = bank[candidate, confirm_cols] - bank[public.noop, confirm_cols] \
            - public.costs[candidate] + public.costs[public.noop]
        episodes += 2 * pairs
        # confirmation_bound(d, s) uses radius 2 s sqrt(log(1/delta)/n), i.e. a difference proxy s*sqrt(2):
        mean, radius = confirmation_bound(diffs, sigma_pair / np.sqrt(2), delta)
        validation = {"mean": mean, "radius": radius, "lower_bound": mean - radius, "pairs": pairs,
                      "delta": delta, "paired": True}
        if mean - radius > 0:
            selected = candidate
    return {"selected_index": int(selected), "proposed_index": candidate, "audit": None,
            "validation": validation, "discovery": proposal, "episodes": episodes,
            "variant": "cora_crn: shared episode streams + paired confirmation"}

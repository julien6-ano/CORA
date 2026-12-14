"""Organizational layer (MOISE+-like) for CORA-style reconfiguration.

Structural specification: two roles, ``scout`` (drones) and ``crew`` (fire
engines), grouped into *groups* (e.g. a North and a South triad: two scouts and
one crew each).

Functional specification: missions are patrol sectors (scouts) and zones of
responsibility or ``roam`` (crews), see :func:`brasier.env.crew_missions`.

Deontic specification (norms): inside a group, scouts must cover the group's
sectors, exactly one scout per sector (a permutation), and each crew may only
commit to the missions listed for its group. An *organization* is the final
assignment vector ``[sector of drone_0..D-1, mission of firefighter_0..F-1]``.

Because norms are stated per group, the admissible catalogue is the product of
the groups' local states (rectangular closure), which is what CORA's
reference-coded value coordinates require. Whether groups are also *causally*
separate is an empirical question here: the shared station, shared water
points and a fire front that ignores sector borders couple them physically.
"""
from dataclasses import dataclass
from itertools import permutations, product

import jax
import jax.numpy as jnp
import numpy as np

from brasier.env import Brasier
from brasier.policies import ScriptedTeam, rollout_final


@dataclass(frozen=True)
class Group:
    name: str
    drones: tuple        # drone indices
    sectors: tuple       # sectors the group's drones must cover (one each)
    crews: tuple         # firefighter indices
    crew_options: tuple  # admissible crew missions (sector index, or env.roam)


@dataclass(frozen=True)
class OrgSpec:
    groups: tuple
    n_drones: int
    n_crews: int
    baseline: tuple      # status-quo assignment vector
    edit_cost: float = 0.0   # known cost per changed commitment, in return units

    # ----------------------------------------------------------- catalogue
    def local_states(self, g: Group):
        return [(perm, crew) for perm in permutations(g.sectors)
                for crew in product(g.crew_options, repeat=len(g.crews))]

    def compose(self, locals_):
        a = np.full(self.n_drones + self.n_crews, -1, np.int32)
        for g, (perm, crew) in zip(self.groups, locals_):
            a[list(g.drones)] = perm
            a[[self.n_drones + j for j in g.crews]] = crew
        return a

    def catalogue(self):
        """All admissible assignment vectors, [K, D+F] (product of group local states)."""
        return np.stack([self.compose(c) for c in product(*(self.local_states(g) for g in self.groups))])

    def blocks(self):
        """Agent-index partition (drones first, then crews), one block per group."""
        return [tuple(g.drones) + tuple(self.n_drones + j for j in g.crews) for g in self.groups]

    def baseline_index(self, cat):
        return int(np.flatnonzero((cat == np.asarray(self.baseline)).all(1))[0])

    def costs(self, cat):
        """Known edit costs: changed commitments relative to the status quo."""
        return self.edit_cost * (cat != np.asarray(self.baseline)).sum(1)

    def validate(self, a):
        a = np.asarray(a)
        if a.shape != (self.n_drones + self.n_crews,):
            raise ValueError("one commitment per agent required")
        for g in self.groups:
            if sorted(a[list(g.drones)]) != sorted(g.sectors):
                raise ValueError(f"group {g.name}: each sector needs exactly one scout")
            if not all(a[self.n_drones + j] in g.crew_options for j in g.crews):
                raise ValueError(f"group {g.name}: crew mission not permitted")
        return a

    def describe(self, a, env: Brasier):
        a = np.asarray(a)
        return ({f"drone_{i}": f"sector_{a[i] + 1}" for i in range(self.n_drones)}
                | {f"firefighter_{j}": env.crew_missions[a[self.n_drones + j]] for j in range(self.n_crews)})


def triads(env: Brasier, edit_cost=0.0):
    """CORA's canonical case: two triads (2 scouts + 1 crew), six local states each.

    Requires 4 drones (2x2 sectors: 1 NW, 2 NE, 3 SW, 4 SE) and 2 crews.
    North = drones 0,1 on sectors {1,2} + crew 0 in {zone 1, zone 2, roam};
    South = drones 2,3 on sectors {3,4} + crew 1 in {zone 3, zone 4, roam}.
    K = 36 organizations, CORA value dimension D = 1 + 5 + 5 = 11.
    """
    c = env.config
    if c.n_drones != 4 or c.n_firefighters != 2:
        raise ValueError("triads() needs 4 drones and 2 firefighters")
    r = env.roam
    groups = (Group("north", (0, 1), (0, 1), (0,), (0, 1, r)),
              Group("south", (2, 3), (2, 3), (1,), (2, 3, r)))
    return OrgSpec(groups, 4, 2, baseline=(0, 1, 2, 3, r, r), edit_cost=edit_cost)


# ------------------------------------------------------------- evaluation
def make_evaluator(env: Brasier, policy=None, steps=None):
    """Returns f(assignments [K, D+F], keys [N]) -> per-episode returns [K, N].

    The same keys are used for every organization (common random numbers:
    same territory, fire starts, wind and fire noise), so paired differences
    between organizations have low variance. One compilation for all K.
    """
    policy = policy or ScriptedTeam(env)
    D = env.config.n_drones

    def episode(assign, key):
        k0, k1 = jax.random.split(key)
        _, state = env.reset(k0)
        _, state = env.reassign(state, assign[:D], assign[D:])
        final, ret = rollout_final(env, policy, k1, steps=steps, state=state)
        m = env.metrics(final)
        return ret, m["houses_lost"], m["damage"]

    f = jax.jit(jax.vmap(jax.vmap(episode, (None, 0)), (0, None)))

    def evaluate(assignments, keys, chunk=6, key_chunk=256):
        a = np.asarray(assignments)
        k = len(a)
        a = np.concatenate([a, np.repeat(a[:1], (-k) % chunk, 0)])  # fixed chunk shape: one compilation
        kc = min(key_chunk, len(keys))
        if len(keys) % kc:
            raise ValueError("number of keys must be a multiple of key_chunk")
        res = [[f(jnp.asarray(a[i:i + chunk]), keys[j:j + kc]) for j in range(0, len(keys), kc)]
               for i in range(0, len(a), chunk)]
        ret, houses, dmg = (np.concatenate([np.concatenate([np.asarray(o[m]) for o in row], 1) for row in res])[:k]
                            for m in range(3))
        return {"return": ret, "houses_lost": houses, "damage": dmg}

    return evaluate

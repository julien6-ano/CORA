"""Atomic transaction quotient; continuation context is part of equivalence."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class AtomicTransaction:
    identifier: str
    organization: tuple[int,...]
    cost: float
    context: str
    controller: str
    policy_state: str
    atomic: bool=True
    admissible: bool=True


def quotient(transactions):
    representatives={};aliases={}
    for t in transactions:
        if not t.atomic:raise ValueError('History-dependent/sequential transactions cannot use the atomic quotient')
        if not math.isfinite(t.cost) or t.cost<0:raise ValueError('Known finite nonnegative transaction cost required')
        if not t.admissible:continue
        key=(t.context,t.controller,t.policy_state,t.organization)
        aliases.setdefault(key,[]).append(t.identifier)
        if key not in representatives or (t.cost,t.identifier)<(representatives[key].cost,representatives[key].identifier):representatives[key]=t
    return representatives,aliases

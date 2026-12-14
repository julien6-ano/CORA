"""Static permission/cardinality profile for one mission commitment per agent.

This is a bounded prototype of MOISE+ commitments, not a complete MOISE+ runtime.
The original unique-executor profile remains unchanged.
"""
from dataclasses import dataclass
import numpy as np
from cora.organization import OrganizationSpec


@dataclass(frozen=True)
class MissionCommitmentSpec(OrganizationSpec):
    minimum: tuple[int,...] = (0,0,0)
    maximum: tuple[int,...] = (3,3,3)

    def __post_init__(self):
        super().__post_init__()
        count=len(self.missions)
        if len(self.minimum)!=count or len(self.maximum)!=count or any(
            type(lo) is not int or type(hi) is not int or not 0<=lo<=hi<=len(self.agents)
            for lo,hi in zip(self.minimum,self.maximum)):
            raise ValueError('Invalid mission commitment cardinalities')

    def validate(self,org):
        assignments,roles=np.asarray(org.assignments),np.asarray(org.roles)
        n=len(self.agents);m=len(self.missions)
        if assignments.shape!=(n,) or roles.shape!=(n,) or not all(np.issubdtype(x.dtype,np.integer) for x in (assignments,roles)):
            raise ValueError('Commitments and roles must be integer vectors of agent count')
        if np.any(assignments<0) or np.any(assignments>=m) or np.any(roles<0) or np.any(roles>=len(self.role_names)):
            raise ValueError('Unknown mission or role')
        counts=np.bincount(assignments,minlength=m)
        if np.any(counts<self.minimum) or np.any(counts>self.maximum):
            raise ValueError('Mission commitment cardinality violated')
        if not np.all(np.asarray(self.permissions)[roles,assignments]):
            raise ValueError('Role is not permitted to commit to mission')
        version=np.asarray(org.version)
        if version.shape!=() or not np.issubdtype(version.dtype,np.integer) or version<0:
            raise ValueError('Organization version must be nonnegative integer scalar')

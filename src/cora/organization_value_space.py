"""Public semantic value coordinates for causally separable organization blocks.

Constructing coordinates does not establish causal separability. The caller must
justify the factorization of continuation return and final-state semantics.
Normative feasibility must supply the required anchor organizations.
"""
from dataclasses import dataclass
from math import prod
import numpy as np


@dataclass(frozen=True)
class OrganizationValueSpace:
    features:np.ndarray
    anchors:tuple[int,...]
    anchor_weights:np.ndarray
    levels:tuple[tuple[tuple[int,...],...],...]
    blocks:tuple[tuple[int,...],...]

    @classmethod
    def from_assignments(cls,assignments,causal_blocks,baseline=0):
        states=np.asarray(assignments)
        if states.ndim!=2 or not np.issubdtype(states.dtype,np.integer):raise ValueError('Integer organization-assignment matrix required')
        if not 0<=baseline<len(states):raise ValueError('Invalid baseline row')
        blocks=tuple(tuple(b) for b in causal_blocks)
        if sorted(i for block in blocks for i in block)!=list(range(states.shape[1])):raise ValueError('Causal blocks must partition the agents')
        projections=[tuple(tuple(row[list(block)]) for row in states) for block in blocks]
        levels=tuple(tuple(sorted(set(projection))) for projection in projections)
        present={tuple(projection[i] for projection in projections) for i in range(len(states))}
        # Every projected row already belongs to the product. Equal cardinality
        # establishes closure without constructing an exponential missing set.
        if len(present)!=prod(map(len,levels)):raise ValueError('Admissible organization catalogue lacks rectangular block closure')
        ref=tuple(projection[baseline] for projection in projections)
        columns=[np.ones(len(states))];anchors=[int(baseline)]
        for group,values in enumerate(levels):
            for value in values:
                if value==ref[group]:continue
                columns.append(np.array([state==value for state in projections[group]],float))
                desired=list(ref);desired[group]=value
                anchor=next(i for i in range(len(states)) if tuple(p[i] for p in projections)==tuple(desired))
                anchors.append(anchor)
        features=np.stack(columns,1);weights=np.linalg.solve(features[anchors].T,features.T).T
        if np.linalg.matrix_rank(features)!=features.shape[1]:raise RuntimeError('Semantic anchor design failed rank invariant')
        return cls(features,tuple(anchors),weights,levels,blocks)

    @property
    def dimension(self):return self.features.shape[1]

    def construction_metadata(self):
        """Public construction only; no fitted coefficients or outcome values."""
        return {'construction':'reference_coded_block_states','blocks':[list(b) for b in self.blocks],
                'anchors':list(self.anchors),'dimension':self.dimension,
                'local_state_counts':[len(v) for v in self.levels],
                'assumptions':['final_entity_sufficient_for_continuation','additive_causal_blocks',
                               'rectangular_admissibility','executable_anchors'],
                'causal_factorization_certified_by_encoder':False}

    def predict_from_anchor_means(self,means):
        means=np.asarray(means,float)
        if means.shape!=(len(self.anchors),) or not np.isfinite(means).all():raise ValueError('One finite mean per anchor required')
        return self.anchor_weights@means

    def fixed_design_radii(self,sigma,repetitions,delta):
        if not np.isfinite(sigma) or sigma<0 or not isinstance(repetitions,(int,np.integer)) or repetitions<1 or not 0<delta<1:raise ValueError('Known nonnegative sigma, positive integer repetitions and delta required')
        # Union bound across the finite catalogue; fixed design only.
        return sigma*np.linalg.norm(self.anchor_weights,axis=1)*np.sqrt(2*np.log(2*len(self.features)/delta)/repetitions)

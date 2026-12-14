"""Conditional CORA proposals when the route itself affects behavior.

A finite *path* is a catalogue element.  Its expected return includes the
entire rollout during and after its edits.  This changes the estimand and
requires path-specific experiments; terminal-organization observations may
not be relabeled as path observations.  Standard CORA model/noise bounds apply
to the supplied path features.  No physical safety or automatic deployment is
claimed.  The caller fixes feature geometry before using assessment outcomes.
"""
from __future__ import annotations

import math
import numpy as np

from .box_reconstruction import affine_box_intervals
from .identified_set import identified_intervals
from .paths import Edge


def path_catalogue(paths, edges, initial):
    """Validate complete trajectories of discrete edits and sum known costs.

    ``paths`` include the one-vertex no-edit baseline. All paths must start at
    ``initial``; distinct histories may have the same terminal organization.
    This function does not measure continuous execution costs or durations.
    """
    if type(initial) is not int or initial < 0 or not paths:
        raise ValueError('A nonnegative initial state and nonempty paths are required')
    graph = {}
    for edge in edges:
        if not isinstance(edge, Edge) or type(edge.source) is not int or type(edge.target) is not int:
            raise ValueError('Edges must have integer endpoints')
        if edge.source < 0 or edge.target < 0 or edge.source == edge.target or not math.isfinite(edge.cost) or edge.cost < 0:
            raise ValueError('Edges require distinct nonnegative endpoints and known nonnegative costs')
        if (edge.source, edge.target) in graph:
            raise ValueError('Parallel edits need a distinct state or explicit identifier')
        graph[(edge.source, edge.target)] = float(edge.cost)
    result = []
    seen = set()
    for path in paths:
        path = tuple(path)
        if not path or path[0] != initial or any(type(v) is not int or v < 0 for v in path):
            raise ValueError('Every nonempty path must start at the initial state')
        if path in seen:
            raise ValueError('Duplicate path')
        seen.add(path)
        cost = 0.0
        for pair in zip(path, path[1:]):
            if pair not in graph:
                raise ValueError('Path uses an inadmissible edit')
            cost += graph[pair]
        result.append({'states': list(path), 'terminal': path[-1], 'cost': cost})
    baseline = (initial,)
    if baseline not in seen:
        raise ValueError('The no-edit path is required as baseline')
    return {'paths': result, 'baseline': next(i for i, row in enumerate(result) if tuple(row['states']) == baseline),
            'semantics': 'complete route is distinct even when terminal organizations agree; costs exclude unmeasured latency',
            'physical_transition_cost_established': False}


def propose_path(features, paths, edges, initial, experiments, means, radii,
                 structural_bound, *, targets=None):
    """Select a path by a conditional lower bound, preserving full histories.

    ``means`` and ``radii`` refer to returns of complete path executions, with
    any explicit edge charges excluded from rewards to avoid double counting.
    An infeasible or numerically failed model leads to the no-edit baseline.
    Assumptions H3/H4 are caller obligations; no adoption is authorized.
    """
    catalogue = path_catalogue(paths, edges, initial)
    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or x.shape[0] != len(paths):
        raise ValueError('One public feature row per path is required')
    costs = [row['cost'] for row in catalogue['paths']]
    baseline = catalogue['baseline']
    targets = list(range(len(paths))) if targets is None else targets
    affine = affine_box_intervals(x, experiments, means, radii, costs,
                                  structural_bound, baseline=baseline, targets=targets)
    y = np.asarray(means, dtype=float)
    rho = np.asarray(radii, dtype=float)
    compatible = identified_intervals(x, experiments, y-rho, y+rho, costs,
        baseline=baseline, targets=targets, structural_bound=structural_bound,
        assumptions_established=False)
    selected = (baseline if compatible['status'] in ('inconsistent_model', 'numerical_failure')
                else affine['suggested_index'])
    return {'path_catalogue': catalogue, 'selected_path_index': selected,
            'selected_path': catalogue['paths'][selected], 'intervals': affine['intervals'],
            'model_status': compatible['status'], 'adoption_authorized': False,
            'scope': 'conditional on valid path-model residual and joint noise bounds; not trajectory safety'}

"""Controlled C2 validation with known errors and observation distribution.

This is a numerical model, not an experiment on physical agents.  References
are exact by construction.  The stress case violates the declared bound and
has no certificate.  The same public CORA selector serves all domains.
"""
from __future__ import annotations

from itertools import product
import numpy as np

from cora.constrained.features import BlockFeatures
from .prospective import analyze_scene


def controlled_scene(seed, condition):
    if type(seed) is not int or seed < 0 or condition not in ("valid", "stress"):
        raise ValueError("A nonnegative seed and a valid or stress condition are required")
    states = list(product(range(6), repeat=2))
    x = BlockFeatures((6, 6)).matrix(states)
    baseline = states.index((0, 0))
    rng = np.random.default_rng(seed)
    beta = rng.normal(0, .3, x.shape[1])
    eta, sigma, count, delta = .2, .1, 16, .05
    if condition == "valid":
        residual = rng.uniform(-eta, eta, len(states))
        bound_status = "established by bounded residual construction"
    else:
        # A checkerboard interaction of amplitude 3 eta has minimax additive
        # residual 3 eta on a 2x2 subcatalogue, so declared eta is false.
        residual = np.array([3*eta*((-1.)**(i+j)) for i, j in states])
        bound_status = "deliberately violated: checkerboard interaction"
    truth = x @ beta + residual
    accessible = [i for i, s in enumerate(states) if s not in ((1, 1), (2, 2))]
    order, rank = [baseline], int(np.linalg.matrix_rank(x[[baseline]]))
    for i in accessible:
        if i == baseline:
            continue
        newrank = int(np.linalg.matrix_rank(x[order + [i]]))
        if newrank > rank:
            order.append(i)
            rank = newrank
    order += [i for i in accessible if i not in order]
    probes = order[:11]
    noise = rng.normal(0, sigma, (len(probes), count))
    observed = truth[probes, None] + noise
    rho = sigma*np.sqrt(2*np.log(2*len(probes)/delta)/count)
    costs = [float(.01*sum(v != 0 for v in state)) for state in states]
    return {"format": "cora-prospective-scene-v1", "domain": "controlled",
            "context": condition, "scene_seed": seed, "states": [list(s) for s in states],
            "features": x.tolist(), "baseline": baseline, "accessible": accessible,
            "targets": list(range(len(states))), "costs": costs, "experiments": probes,
            "means": observed.mean(axis=1).tolist(), "radii": [float(rho)]*len(probes),
            "structural_bound": eta, "reference_means": truth.tolist(),
            "assumptions": {"H1": "controlled synthetic static values", "H2": "declared finite catalogue and costs",
                            "H3": bound_status, "H4": "established independent Gaussian noise with known sigma",
                            "H5": "fixed rank-first design and sample counts"},
            "seeds": {"development": [], "calibration": [], "observations": [], "reference": []},
            "metadata": {"access": "restricted", "prefix": len(probes), "budget": count*len(probes),
                         "observation_counts": [count]*len(probes), "reference_radii": [0.]*len(states),
                         "reference_role": "exact synthetic reference by construction", "noise_sigma": sigma,
                         "noise_samples": noise.tolist(), "actual_max_residual": float(np.max(np.abs(residual))),
                         "beta": beta.tolist(), "actual_residual": residual.tolist(), "delta": delta}}


def run_controlled(n, master_seed):
    if type(n) is not int or n < 1 or type(master_seed) is not int or master_seed < 0:
        raise ValueError("Positive count and nonnegative master seed required")
    result = []
    for condition in ("valid", "stress"):
        for i in range(n):
            scene = controlled_scene(master_seed + i, condition)
            analyzed = analyze_scene(scene)
            analyzed["scene"] = scene  # private data archived only after selection
            result.append(analyzed)
    return result

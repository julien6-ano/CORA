#!/usr/bin/env python3
"""Post-hoc BRASIER common-random-numbers and reference precision pilot."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from cora.reconfiguration.paired_concentration import paired_intervals


def summarize(v):
    a = np.asarray(v, dtype=float)
    a = a[np.isfinite(a)]
    return {"n": len(a), "median": float(np.median(a)) if len(a) else None,
            "q10": float(np.quantile(a, .1)) if len(a) else None,
            "q90": float(np.quantile(a, .9)) if len(a) else None}


def measure(bank, base, n, costs):
    x = bank[:, :n]
    b = paired_intervals(x, base, method="bernstein")
    h = paired_intervals(x, base, method="hoeffding")
    idx = b["indices"]
    d = x[idx] - x[base]
    var_paired = d.var(axis=1, ddof=1)
    var_independent = x[idx].var(axis=1, ddof=1) + x[base].var(ddof=1)
    ratio = np.divide(var_paired, var_independent, out=np.full_like(var_paired, np.nan), where=var_independent > 0)
    cov = ((x[idx] - x[idx].mean(axis=1, keepdims=True)) * (x[base] - x[base].mean())).sum(axis=1)/(n-1)
    den = np.sqrt(x[idx].var(axis=1, ddof=1) * x[base].var(ddof=1))
    correlation = np.divide(cov, den, out=np.full_like(cov, np.nan), where=den > 0)
    # Plug-in normal 95% sample-size estimate for a single contrast, not a
    # guarantee: no multiplicity, model uncertainty or pilot uncertainty.
    desired = .01
    n_normal = (1.96 ** 2) * var_paired / desired ** 2
    def projected_n(var, target):
        # Plug-in only: variance itself is uncertain and n was not simulated.
        log_term = math.log(4 * len(idx) / .05)
        lo, hi = 2, 10_000_000
        while lo < hi:
            mid = (lo + hi) // 2
            width = math.sqrt(2 * var * log_term / mid) + 14 * log_term / (3 * (mid - 1))
            if width <= target:
                hi = mid
            else:
                lo = mid + 1
        return lo
    return {"paired_variance": var_paired.tolist(), "variance_ratio": ratio.tolist(),
            "correlation": correlation.tolist(), "mean_difference": b["mean"].tolist(),
            "bernstein_radius": b["radius"].tolist(), "hoeffding_radius": h["radius"].tolist(),
            "bernstein_significant_net_gains": int(np.sum(b["lower"] - costs[idx] > 0)),
            "hoeffding_significant_net_gains": int(np.sum(h["lower"] - costs[idx] > 0)),
            "plug_in_normal_n_halfwidth_0_01": n_normal.tolist(),
            "plug_in_bernstein_n_halfwidth_0_01": [projected_n(v, .01) for v in var_paired],
            "plug_in_bernstein_n_halfwidth_0_003": [projected_n(v, .003) for v in var_paired]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(glob.glob("outputs/prospective_grid5000/cora-prospective-final-*/remote/output/brasier/*/*/full/raw_banks.npz"))
    cfg = json.loads(Path("configs/prospective_final_v1.json").read_text())
    expected = {(c, int(s)) for c in ("forecast_day", "open_season") for s in cfg["scene_seeds"]}
    seen = set()
    results = []
    for path in paths:
        path = Path(path)
        scene = json.loads((path.parent / "scene.json").read_text())
        key = (scene["context"], scene["scene_seed"])
        if key in seen or key not in expected:
            raise ValueError(f"Unexpected or duplicate scene {key}")
        seen.add(key)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != scene["metadata"]["raw_banks_sha256"]:
            raise ValueError(f"Integrity failure: {path}")
        with np.load(path) as bank:
            result = {"context": key[0], "seed": key[1], "bank_sha256": sha, "partitions": {}}
            for partition in ("observations", "reference"):
                ids = bank[partition + "_indices"].astype(int)
                values = bank[partition + "_normalized_return"]
                if len(set(ids)) != len(ids) or ids.shape[0] != values.shape[0]:
                    raise ValueError("Invalid organization index mapping")
                base = np.flatnonzero(ids == scene["baseline"])
                if len(base) != 1:
                    raise ValueError("Baseline missing from bank")
                costs = np.asarray(scene["costs"], dtype=float)[ids]
                result["partitions"][partition] = {str(n): measure(values, int(base[0]), n, costs) for n in (16, 32, 64)}
        results.append(result)
    if seen != expected:
        raise ValueError(f"Incomplete campaign: missing {expected - seen}")
    summary = {}
    for context in ("forecast_day", "open_season"):
        group = [r for r in results if r["context"] == context]
        summary[context] = {}
        for partition in ("observations", "reference"):
            summary[context][partition] = {}
            for n in (16, 32, 64):
                rows = [r["partitions"][partition][str(n)] for r in group]
                fields = ("paired_variance", "variance_ratio", "correlation", "bernstein_radius", "hoeffding_radius", "plug_in_normal_n_halfwidth_0_01", "plug_in_bernstein_n_halfwidth_0_01", "plug_in_bernstein_n_halfwidth_0_003")
                s = {f: summarize([v for row in rows for v in row[f]]) for f in fields}
                s["scenes"] = len(rows)
                s["scenes_with_certified_net_gain"] = {method: sum(row[f"{method}_significant_net_gains"] > 0 for row in rows) for method in ("bernstein", "hoeffding")}
                s["mean_abs_signal"] = summarize([abs(v) for row in rows for v in row["mean_difference"]])
                summary[context][partition][str(n)] = s
    result = {"purpose": "Exploratory analysis on already-inspected data; not a new experiment or a preregistered claim.",
              "reference_role": "Evaluation only; never supplied to a deployment selector.",
              "validity": "Bounds require independent identically distributed episode streams conditional on scene, fixed n, fixed contrast family and true bounded support; not verified as floating-point certificates. They do not validate H3.",
              "variance_ratio": "var(return_a-return_baseline)/(var(return_a)+var(return_baseline)); below 1 means paired variance reduction relative to independent samples with the same marginal distributions.",
              "confidence": "Per scene and fixed partition/prefix, 95% simultaneous across nonbaseline contrasts; no simultaneous guarantee across contexts, scenes, partitions, prefixes, methods or subsequent selection of method.",
              "plug_in_size": "Normal approximation (one prespecified contrast, no multiplicity) and empirical-Bernstein fixed-family extrapolation use variance estimates from 64 episodes as if exact. Sample-size projections are diagnostic only, not a power calculation, formal guarantee, or new measurements.",
              "counts": {"scenes_per_context": len(cfg["scene_seeds"]), "observation_orgs": 11, "reference_orgs": 36},
              "summary": summary, "rows": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def finite_json(v):
        if isinstance(v, dict):
            return {k: finite_json(x) for k, x in v.items()}
        if isinstance(v, list):
            return [finite_json(x) for x in v]
        if isinstance(v, float) and not math.isfinite(v):
            return None
        return v
    with args.output.open("x") as f:
        json.dump(finite_json(result), f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Recalculate between-unit regret dispersion from recorded prospective data.

This only summarises recorded reference-point regrets. It does not rerun
simulators or estimate the Monte Carlo reference error independently.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

METHODS = ("cora", "best_observed", "best_observed_mean", "point_estimate", "status_quo")
CONTEXTS = (
    ("jaxnav", "isolated", "JaxNav isolated"),
    ("jaxnav", "shared", "JaxNav shared"),
    ("brasier", "forecast_day", "BRASIER forecast"),
    ("brasier", "open_season", "BRASIER season"),
)


def calculate(records):
    groups = defaultdict(list)
    for record in records:
        item = record["evaluation"]
        groups[item["domain"], item["context"], item["access"]].append(item)
    expected = {(domain, context, access) for domain, context, _ in CONTEXTS
                for access in ("full", "restricted")}
    if set(groups) != expected:
        raise ValueError(f"Unexpected groups: {set(groups) ^ expected}")
    results = []
    for domain, context, label in CONTEXTS:
        for access in ("full", "restricted"):
            entries = groups[domain, context, access]
            seeds = [item["scene_seed"] for item in entries]
            if len(entries) != 86 or len(set(seeds)) != 86:
                raise ValueError(f"Expected 86 distinct units for {domain}/{context}/{access}")
            deviations = []
            for method in METHODS:
                values = [float(item["C3"][method]["regret_reference_point"]) for item in entries]
                if not all(math.isfinite(value) for value in values):
                    raise ValueError(f"Non-finite regret for {domain}/{context}/{access}/{method}")
                deviations.append(stdev(values))
            digits = 5 if domain == "jaxnav" else 6
            results.append((label, access.capitalize(), [f"{v:.{digits}f}" for v in deviations]))
    return results


def check_paper_means(records, tex):
    """Check printed mean regrets and paired scene sets against recorded data.

    This checks the rounded table, not the bootstrap intervals or provenance.
    """
    calculate(records)  # Reject missing groups, duplicate seeds, and nonfinite values.
    groups = defaultdict(list)
    for record in records:
        item = record["evaluation"]
        groups[item["domain"], item["context"], item["access"]].append(item)
    marker = tex.index(r"\label{tab:prospective}")
    start = tex.rfind(r"\begin{table*}", 0, marker)
    if start < 0:
        raise ValueError("Prospective table not found")
    table = tex[start:marker]
    seen = set()
    domains = {"JaxNav": "jaxnav", "BRASIER": "brasier"}
    contexts = {"Isolated": "isolated", "Shared": "shared",
                "Forecast day": "forecast_day", "Open season": "open_season"}
    for line in table.splitlines():
        fields = [part.strip().removesuffix(r"\\").strip() for part in line.split("&")]
        if len(fields) != 8 or fields[0] not in domains:
            continue
        domain, context, access = domains[fields[0]], contexts[fields[1]], fields[2].lower()
        key = (domain, context, access)
        if key in seen or key not in groups:
            raise ValueError(f"Unexpected or duplicate table row: {key}")
        seen.add(key)
        for method, printed in zip(METHODS, fields[3:]):
            value = float(printed)
            if not math.isfinite(value) or "." not in printed:
                raise ValueError(f"Invalid printed value: {printed}")
            places = len(printed.partition(".")[2])
            actual = mean(float(item["C3"][method]["regret_reference_point"])
                          for item in groups[key])
            if abs(actual - value) > 0.5 * 10 ** -places + 1e-12:
                raise ValueError(f"Mean mismatch for {key}/{method}: {actual} vs {printed}")
    if seen != set(groups):
        raise ValueError(f"Table rows differ from recorded groups: {seen ^ set(groups)}")
    for domain, context, _ in CONTEXTS:
        full = {item["scene_seed"] for item in groups[domain, context, "full"]}
        restricted = {item["scene_seed"] for item in groups[domain, context, "restricted"]}
        if full != restricted:
            raise ValueError(f"Access conditions use different scenes for {domain}/{context}")
    return len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="recorded prospective results.json")
    parser.add_argument("--check-tex", type=Path, help="also verify the eight table rows in this LaTeX source")
    parser.add_argument("--check-paper", type=Path, help="also verify printed prospective mean regrets and scene pairing")
    args = parser.parse_args()
    records = json.loads(args.results.read_text(encoding="utf-8"))
    rows = calculate(records)
    tex = args.check_tex.read_text(encoding="utf-8") if args.check_tex else None
    for label, access, values in rows:
        fields = [label, access, *values]
        print(" & ".join(fields) + r" \\")
        if tex is not None:
            occurrences = sum([field.strip() for field in line.split("&")] == fields
                              for line in tex.replace(r"\\", "").splitlines())
            if occurrences != 1:
                raise ValueError(f"Expected one matching LaTeX row for {label}/{access}; got {occurrences}")
    if tex is not None:
        print("Eight LaTeX rows match the recorded regrets.")
    if args.check_paper is not None:
        count = check_paper_means(records, args.check_paper.read_text(encoding="utf-8"))
        print(f"{count} paper rows match recorded means; scene sets match across access conditions.")


if __name__ == "__main__":
    main()

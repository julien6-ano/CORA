"""Render prospective C1--C3 evidence without modifying the manuscript.

Plots are grouped per domain, not across incomparable reward scales.  They
visualize reported numbers only and never infer equivalence or certification.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .prospective_report import report as make_report


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _key(row):
    return tuple(row.get(k) for k in ("domain", "context", "access", "prefix", "budget"))


def _label(group):
    prefix = "–" if group.get("prefix") is None else str(group["prefix"])
    budget = "–" if group.get("budget") is None else str(group["budget"])
    return f"{group['context']} | {group['access']} | k={prefix} | B={budget} | n={group['scene_count']}"


def _safe_name(value):
    out = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value)).strip("_").lower()
    if not out:
        raise ValueError("Invalid empty domain label")
    return out


def _banner(stage, family_status):
    if stage == "pilot":
        return "PILOT — EXPLORATORY; INSUFFICIENT FOR CONFIRMATION"
    if family_status != "caller_declared_before_analysis":
        return "EXPLORATORY COMPARISONS; FAMILY NOT DECLARED IN ADVANCE"
    return "CONDITIONAL ANALYSIS; REFERENCE DETAILS BELOW"


def _reference_note(domain):
    # Describes the current prospective adapters, not all conceivable runs
    # of either simulator. If those adapters change, revisit this wording.
    if domain.lower() == "jaxnav":
        return "JaxNav: deterministic values for recorded fixed scenes; generalization across scenes remains statistical."
    if domain.lower() == "brasier":
        return "BRASIER: independent finite Monte Carlo reference estimates; their uncertainty is not propagated."
    return "Reference provenance and uncertainty: see the accompanying report and protocol."


def _base(domain, claim, groups, stage, family_status):
    fig, ax = plt.subplots(figsize=(10.8, max(3.6, 1.1 + .58*len(groups))))
    fig.suptitle(f"{domain.upper()} · {claim}", fontsize=13, fontweight="bold", x=.02, ha="left")
    ax.set_yticks(range(len(groups)), [_label(g) for g in groups], fontsize=8)
    ax.set_ylim(len(groups) - .5, -.5)
    ax.grid(axis="x", color=".87", linewidth=.7, zorder=0)
    ax.set_axisbelow(True)
    fig.text(.02, .91, _banner(stage, family_status), fontsize=8, color="#9c3d10", weight="bold")
    fig.text(.02, .015, _reference_note(domain),
             fontsize=7, color=".3")
    fig.subplots_adjust(left=.43, right=.97, top=.80, bottom=.14)
    return fig, ax


def _c1(domain, groups, stage, family_status):
    fig, ax = _base(domain, "C1 — Identifiability", groups, stage, family_status)
    for i, g in enumerate(groups):
        metric = g["C1"]["identifiable_fraction"]
        value = metric["mean"]
        if value is None:
            ax.text(.015, i, "missing", va="center", fontsize=8, color=".4")
            continue
        ax.barh(i, value, height=.54, color="#4c78a8", zorder=2)
        ci = metric["scene_bootstrap_95_percent"]
        if ci is not None:
            ax.plot(ci, [i, i], color="black", linewidth=1.5, zorder=3)
            ax.plot(ci, [i, i], "|", color="black", markersize=6, zorder=3)
        ax.annotate(f"{value:.3f}", (value, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Mean identifiable fraction across independent scenes")
    return fig


def _c2(domain, groups, stage, family_status):
    fig, ax = _base(domain, "C2 — Conditional coverage and reference uncertainty", groups, stage, family_status)
    for i, g in enumerate(groups):
        c2 = g["C2"]
        rate = c2["point_simultaneous_coverage_finite"]
        counts = c2["simultaneous_coverage_class_counts"]
        # Uncertain or absent references remain visible, never counted as failures.
        text = f"covered {counts['covered']}; violated {counts['violated']}; uncertain {counts['uncertain']}; unavailable {counts['unavailable']}"
        ax.annotate(text, (0, i), xytext=(2, -13), textcoords="offset points", fontsize=6.7, color=".3")
        if rate["fraction"] is None:
            ax.text(.015, i, "reference unavailable", va="center", fontsize=8, color=".4")
            continue
        x = rate["fraction"]
        ax.scatter([x], [i], color="#e45756", zorder=4, s=30)
        ci = rate["wilson_95_percent"]
        if ci is not None:
            ax.plot(ci, [i, i], color="#e45756", linewidth=1.3, zorder=3)
            ax.plot(ci, [i, i], "|", color="#e45756", markersize=6, zorder=3)
    ax.set_xlim(-.02, 1.04)
    ax.set_xlabel("Point-reference simultaneous coverage among finite targets (95% Wilson)")
    fig.text(.02, .07, "H3 is reported per group in the caption; empirical coverage does not establish a residual bound.",
             fontsize=7, color=".3")
    return fig


def _c3(domain, groups, comparisons, stage, family_status):
    fig, ax = _base(domain, "C3 — Paired regret differences", groups, stage, family_status)
    mapping = {(_key(row), row["comparator"]): row for row in comparisons if row["domain"] == domain}
    specs = (("status_quo", "Status quo", "#4c78a8", -.18),
             ("best_observed", "Best observed", "#f58518", 0),
             ("point_estimate", "Point estimate", "#54a24b", .18))
    ax.axvline(0, color=".35", linewidth=.9)
    for method, name, color, offset in specs:
        ax.scatter([], [], color=color, label=name, s=22)
        for i, g in enumerate(groups):
            row = mapping.get((_key(g), method))
            if row is None:
                ax.text(.01, i+offset, "not in family", transform=ax.get_yaxis_transform(), fontsize=6.5, va="center", color=color)
                continue
            if row["mean"] is None:
                ax.text(.01, i+offset, "missing", transform=ax.get_yaxis_transform(), fontsize=6.5, va="center", color=color)
                continue
            mean = row["mean"]
            ci = row["bonferroni_scene_bootstrap_interval"]
            # Hollow markers make small-sample means without an interval explicit.
            ax.scatter([mean], [i+offset], facecolor=color if ci is not None else "white",
                       edgecolor=color, zorder=4, s=25, linewidth=1.3)
            if ci is not None:
                ax.plot(ci, [i+offset, i+offset], color=color, linewidth=1.2, zorder=3)
                ax.plot(ci, [i+offset, i+offset], "|", color=color, markersize=6, zorder=3)
    ax.set_xlabel("Mean paired regret: CORA − comparator (lower favors CORA)")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=3, fontsize=7, frameon=False)
    fig.text(.02, .07, "Hollow = no interval computed; intervals, when present, use the declared Bonferroni family.",
             fontsize=7, color=".3")
    return fig


def _c3_secondary(domain, groups, comparisons, stage, family_status):
    fig, ax = _base(domain, "C3 — Secondary comparison with best tested mean", groups, stage, family_status)
    mapping = {_key(row): row for row in comparisons if row["domain"] == domain}
    ax.axvline(0, color=".35", linewidth=.9)
    for i, group in enumerate(groups):
        row = mapping.get(_key(group))
        if row is None or row["mean"] is None:
            ax.text(.01, i, "comparison unavailable", transform=ax.get_yaxis_transform(), fontsize=7, va="center", color=".4")
            continue
        interval = row["unadjusted_scene_bootstrap_95_percent"]
        ax.scatter([row["mean"]], [i], facecolor="#b279a2" if interval is not None else "white",
                   edgecolor="#b279a2", zorder=4, s=30, linewidth=1.3)
        if interval is not None:
            ax.plot(interval, [i, i], color="#b279a2", linewidth=1.2, zorder=3)
            ax.plot(interval, [i, i], "|", color="#b279a2", markersize=6, zorder=3)
    ax.set_xlabel("Mean paired regret: CORA − best tested mean (lower favors CORA)")
    fig.text(.02, .07, "Exploratory secondary comparison; 95% intervals are unadjusted. Hollow = no interval computed.",
             fontsize=7, color=".3")
    return fig


def render_figures(data, output_dir, *, stage="pilot", input_sha256=None,
                   family=None, family_sha256=None, bootstrap_seed=370041, bootstrap_repetitions=5000,
                   include_secondary=False):
    """Render a detailed result list or a cora-prospective-report-v1 object.

    ``output_dir`` must not exist, so a previous analysis is never overwritten.
    Caller-supplied ``input_sha256`` ties plots to the exact input file.
    """
    if stage not in ("pilot", "final"):
        raise ValueError("stage must be pilot or final")
    if isinstance(data, list):
        summary = make_report(data, family=family, bootstrap_seed=bootstrap_seed, bootstrap_repetitions=bootstrap_repetitions)
    elif isinstance(data, dict) and data.get("format") == "cora-prospective-report-v1":
        if family is not None:
            raise ValueError("A completed report already fixes its comparison family")
        summary = data
    else:
        raise ValueError("Input must be detailed scene results or a prospective report")
    groups = summary.get("groups", [])
    if not groups:
        raise ValueError("Report contains no scene groups")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    by_domain = {}
    for group in groups:
        by_domain.setdefault(group["domain"], []).append(group)
    names = [_safe_name(name) for name in by_domain]
    if len(set(names)) != len(names):
        raise ValueError("Domain filenames would collide")
    captions = []
    summary_path = output / "report.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    artifacts = [{"file": summary_path.name, "sha256": _hash(summary_path)}]
    for domain, domain_groups in sorted(by_domain.items()):
        domain_groups.sort(key=lambda g: str(_key(g)))
        h3 = [f"{_label(g)}: {g['C2']['assumption_status_counts']['H3']}" for g in domain_groups]
        descriptions = {
            "c1": "Mean fraction of catalogue targets with identifiable contrasts. Error bars, when available, are descriptive 95% scene bootstrap intervals. Finite-width targets and missing intervals are reported in the source JSON.",
            "c2": "Point-reference simultaneous coverage of finite targets with 95% Wilson intervals, plus counts classified using reference uncertainty. The residual assumption H3 and observed coverage do not establish unconditional coverage. " + _reference_note(domain) + " H3 statuses: " + "; ".join(h3),
            "c3": "Paired CORA minus comparator regret at the scene level; negative values favor CORA. Only available Bonferroni-corrected scene bootstrap intervals are drawn. Hollow markers indicate no interval. An interval crossing zero does not establish equivalence. " + _reference_note(domain)}
        makers = {"c1": lambda: _c1(domain, domain_groups, stage, summary["family_status"]),
                  "c2": lambda: _c2(domain, domain_groups, stage, summary["family_status"]),
                  "c3": lambda: _c3(domain, domain_groups, summary["paired_regret_differences_cora_minus_comparator"], stage, summary["family_status"])}
        secondary = summary.get("secondary_paired_regret_differences_cora_minus_best_observed_mean", [])
        claims = ["c1", "c2", "c3"]
        if include_secondary and any(row["domain"] == domain for row in secondary):
            claims.append("c3_secondary")
            makers["c3_secondary"] = lambda: _c3_secondary(domain, domain_groups, secondary, stage, summary["family_status"])
            descriptions["c3_secondary"] = "Exploratory secondary paired CORA minus best observed mean regret. The comparator maximizes observed net mean over tested reachable organizations and the status quo without confidence bounds. The 95% scene bootstrap interval, when available, is unadjusted and outside the primary family; no interval means no inference. " + _reference_note(domain)
        for claim in claims:
            stem = f"{_safe_name(domain)}_{claim}"
            fig = makers[claim]()
            pdf, png = output / f"{stem}.pdf", output / f"{stem}.png"
            fig.savefig(pdf, metadata={"Creator": "CORA prospective figures", "CreationDate": None, "ModDate": None})
            fig.savefig(png, dpi=180, metadata={"Software": "CORA prospective figures"})
            plt.close(fig)
            captions.append(f"{stem}\n{descriptions[claim]}\n")
            artifacts.extend([{"file": pdf.name, "sha256": _hash(pdf)}, {"file": png.name, "sha256": _hash(png)}])
    captions_path = output / "captions.txt"
    captions_path.write_text("\n".join(captions), encoding="utf-8")
    artifacts.append({"file": captions_path.name, "sha256": _hash(captions_path)})
    provenance = {"format": "cora-prospective-figures-v1", "stage": stage, "input_sha256": input_sha256,
                  "family_sha256": family_sha256,
                  "report_format": summary["format"], "family_status": summary["family_status"],
                  "include_secondary": include_secondary,
                  "family_size": summary["family_size"], "bootstrap_seed": summary["bootstrap_seed"],
                  "bootstrap_repetitions": summary["bootstrap_repetitions"], "script_sha256": _hash(__file__),
                  "python": platform.python_version(), "matplotlib": matplotlib.__version__, "artifacts": artifacts,
                  "limitations": summary["limitations"]}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return provenance

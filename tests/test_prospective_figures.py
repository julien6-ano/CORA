import hashlib
import json
from pathlib import Path
import subprocess
import sys

import matplotlib.pyplot as plt
import pytest

from cora.reconfiguration.prospective_figures import _base, _c3, _reference_note, render_figures
from cora.reconfiguration.prospective_report import report


def row(seed, domain, reference=True):
    vals = {}
    if reference:
        for method, regret in (("cora", .3), ("status_quo", .5), ("best_observed", .4), ("point_estimate", .2)):
            vals[method] = {"regret_reference_point": regret, "gain_reference_point": -regret,
                            "abstained": False, "selected_untested": method == "cora", "harmful_reference_point": True}
    c2 = {"model_status": "compatible"}
    if reference:
        c2.update(point_simultaneous_coverage_finite=True, simultaneous_coverage_class="uncertain")
    return {"format": "cora-prospective-result-v1", "domain": domain, "context": "shared", "scene_seed": seed,
            "access": "restricted", "prefix": 3, "budget": 12,
            "assumptions": {f"H{i}": "assumed" for i in range(1, 6)},
            "C1": {"identifiable_fraction": .75, "finite_fraction": .75, "mean_finite_width": 2.,
                   "mean_untested_finite_width": None, "mean_untested_bias_amplification": None},
            "C2": c2, "C3": vals}


def test_two_domains_render_and_preserve_missing_data(tmp_path):
    rows = [row(1, "jaxnav"), row(2, "jaxnav", False), row(1, "brasier")]
    result = report(rows, bootstrap_repetitions=100)
    out = tmp_path / "figs"
    provenance = render_figures(result, out, stage="pilot", input_sha256="input-hash")
    assert len(provenance["artifacts"]) == 14
    for domain in ("brasier", "jaxnav"):
        for claim in ("c1", "c2", "c3"):
            assert (out / f"{domain}_{claim}.pdf").read_bytes().startswith(b"%PDF")
            assert (out / f"{domain}_{claim}.png").read_bytes().startswith(b"\x89PNG")
    saved = json.loads((out / "report.json").read_text())
    assert saved == result
    assert saved["groups"][1]["C2"]["point_coverage_missing_scenes"] == 1
    assert "does not establish equivalence" in (out / "captions.txt").read_text()
    captions = (out / "captions.txt").read_text()
    assert "JaxNav: deterministic values for recorded fixed scenes" in captions
    assert "BRASIER: independent finite Monte Carlo reference estimates" in captions
    assert provenance["stage"] == "pilot"
    with pytest.raises(FileExistsError):
        render_figures(result, out)


def test_reference_note_is_specific_to_domain():
    assert "deterministic values" in _reference_note("jaxnav")
    assert "Monte Carlo" not in _reference_note("jaxnav")
    assert "Monte Carlo" in _reference_note("brasier")
    assert "see the accompanying report" in _reference_note("other")
    result = report([row(1, "jaxnav")], bootstrap_repetitions=100)
    fig, _ = _base("jaxnav", "C1", result["groups"], "final", "caller_declared_before_analysis")
    assert any("deterministic values" in text.get_text() for text in fig.texts)
    assert not any("MONTE CARLO REFERENCES" in text.get_text() for text in fig.texts)
    plt.close(fig)


def test_c3_does_not_draw_missing_bootstrap_intervals():
    result = report([row(1, "jaxnav"), row(2, "jaxnav")], bootstrap_repetitions=100)
    fig = _c3("jaxnav", result["groups"], result["paired_regret_differences_cora_minus_comparator"],
              "pilot", result["family_status"])
    # The only line is the zero reference: no bootstrap interval for n=2.
    assert len(fig.axes[0].lines) == 1
    plt.close(fig)


def test_cli_accepts_detailed_results_and_tracks_input(tmp_path):
    root = Path(__file__).resolve().parents[1]
    path = tmp_path / "results.json"
    path.write_text(json.dumps([row(1, "brasier")]))
    output = tmp_path / "render"
    subprocess.run([sys.executable, str(root / "scripts/render_prospective_figures.py"),
                    "--input", str(path), "--output", str(output), "--stage", "pilot",
                    "--bootstrap-repetitions", "100"], check=True, capture_output=True, text=True)
    provenance = json.loads((output / "provenance.json").read_text())
    assert provenance["input_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert provenance["family_status"] == "exploratory_observed_groups"
    assert (output / "brasier_c3.png").exists()


def test_optional_secondary_plot_and_old_reports(tmp_path):
    new = row(1, "brasier")
    new["C3"]["best_observed_mean"] = dict(new["C3"]["best_observed"])
    summary = report([new], bootstrap_repetitions=100)
    disabled = tmp_path / "disabled"
    render_figures(summary, disabled)
    assert not (disabled / "brasier_c3_secondary.pdf").exists()
    enabled = tmp_path / "enabled"
    render_figures(summary, enabled, include_secondary=True)
    assert (enabled / "brasier_c3_secondary.pdf").exists()
    assert "unadjusted and outside the primary family" in (enabled / "captions.txt").read_text()
    # Existing reports do not contain the new field and remain renderable.
    summary.pop("secondary_paired_regret_differences_cora_minus_best_observed_mean")
    old = tmp_path / "old"
    render_figures(summary, old, include_secondary=True)
    assert not (old / "brasier_c3_secondary.pdf").exists()

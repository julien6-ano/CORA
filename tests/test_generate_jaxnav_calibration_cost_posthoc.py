import copy
import json

import pytest

from paper.icaps import generate_jaxnav_calibration_cost_posthoc as table


def archived_report():
    return json.loads(table.REPORT.read_text())


def test_table_keeps_shared_scope_and_recorded_workloads():
    report = archived_report()
    rendered = table.render(report)
    for data in report['aggregates']['contexts'].values():
        assert f"{data['reference_rollouts']:,}" in rendered
        assert f"{data['probe_rollouts']:,}" in rendered
    assert 'not an equal-budget method comparison' in rendered
    assert 'not elapsed campaign time' in rendered
    assert 'not all attributable' in rendered
    assert 'a dedicated collection without the additional plans has not been measured' in rendered


def test_bad_provenance_counts_and_nonmatching_calibration_are_refused():
    report = archived_report()
    changed = copy.deepcopy(report)
    changed['units'][0]['seed'] = changed['units'][1]['seed']
    with pytest.raises(ValueError, match='incomplete'):
        table.render(changed)
    changed = copy.deepcopy(report)
    changed['aggregates']['recorded_rollouts_both_contexts'] -= 1
    with pytest.raises(ValueError, match='inconsistent'):
        table.render(changed)
    changed = copy.deepcopy(report)
    changed['recomputed_calibration']['shared']['maximum_score_absolute_difference'] = .1
    with pytest.raises(ValueError, match='calibration replay'):
        table.render(changed)

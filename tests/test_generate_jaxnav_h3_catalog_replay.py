import copy

import pytest

from paper.icaps import generate_jaxnav_h3_catalog_replay as table


def test_replay_paragraph_accounts_for_all_development_and_limits():
    reports, capsule = table.load_reports()
    text = table.render(reports, capsule)
    assert '40 catalogue rollouts' in text
    assert '0 probe-plan rollouts' in text
    assert 'four runs used 160' in text
    assert 'third local-source replay took 26.58 seconds' in text
    assert 'fourth run from a derived capsule' in text
    assert 'first two preceded bytecode-cache isolation' in text
    assert 'not independent scenes' in text
    assert 'population threshold' in text
    assert 'nor demonstrate an end-to-end speedup' in text


def test_replay_paragraph_refuses_incomplete_or_unreproduced_input():
    reports, capsule = table.load_reports()
    with pytest.raises(ValueError, match='all three'):
        table.render(reports[:2], capsule)
    bad = copy.deepcopy(reports)
    bad[-1]['status']['historical_score_comparison']['shared']['absolute_difference'] = .01
    with pytest.raises(ValueError, match='did not reproduce'):
        table.render(bad, capsule)
    bad = copy.deepcopy(reports)
    bad[-1]['status']['execution_controls']['PYTHONPYCACHEPREFIX'] = ''
    with pytest.raises(ValueError, match='isolation'):
        table.render(bad, capsule)
    bad = copy.deepcopy(reports)
    bad[0]['status']['resources']['probe_plan_rollouts'] = 1
    with pytest.raises(ValueError, match='incomplete'):
        table.render(bad, capsule)


def test_failed_fourth_run_reserves_cost_and_cannot_be_reported_as_success():
    reports, capsule = table.load_reports()
    failed = copy.deepcopy(capsule)
    failed['status'] = {'status': 'failed', 'seed': capsule['status']['seed']}
    cost = table.development_charge(reports, failed['status'])
    assert cost == {'completed': 120, 'charged_budget': 160, 'capsule_actual_unknown': True}
    with pytest.raises(ValueError, match='40-rollout budget remains reserved'):
        table.render(reports, failed)

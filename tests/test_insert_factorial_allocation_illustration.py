import json

import pytest

from scripts import insert_factorial_allocation_illustration as insert


def test_illustration_matches_the_same_world_as_the_table():
    report = json.loads((insert.FOLDER/'results.json').read_text())
    sentence = insert.render(report)
    assert 'synthetic additive world with 8 beneficial changes and known bounds' in sentence
    assert '8,208 logical observations per method' in sentence
    assert '$0.196$ lower mean regret than uniform [$0.182$,$0.210$]' in sentence
    assert 'over 500 Monte Carlo draws' in sentence
    assert r'95\% bootstrap interval, unadjusted' in sentence
    assert 'Point estimates perform better here but can yield negative expected gain in another world (supplement)' in sentence


def test_candidate_changes_only_the_expected_c1_sentence():
    original = 'frozen introduction\n' + insert.C1 + '\n' + insert.OLD + '\n' + insert.C2 + '\nend'
    updated = insert.candidate(original, 'generated sentence')
    assert updated == original.replace(insert.OLD, 'generated sentence')
    with pytest.raises(ValueError, match='missing'):
        insert.candidate(original.replace(insert.OLD, ''), 'x')
    with pytest.raises(ValueError, match='duplicated'):
        insert.candidate(original + insert.OLD, 'x')
    with pytest.raises(ValueError, match='outside'):
        insert.candidate(insert.OLD + insert.C1 + insert.C2, 'x')


def test_illustration_refuses_unequal_budget_or_incomplete_cell():
    report = json.loads((insert.FOLDER/'results.json').read_text())
    target = next(cell for cell in report['cells'] if cell['groups'] == 8
                  and cell['logical_budget'] == 8208 and cell['condition'] == 'all_positive')
    target['methods']['point_uniform']['logical_observations'] -= 1
    with pytest.raises(ValueError, match='logical budget'):
        insert.render(report)
    target['methods']['point_uniform']['logical_observations'] += 1
    target['paired']['uniform_star']['mean_regret_difference'] = 1
    with pytest.raises(ValueError, match='comparison'):
        insert.render(report)
    target['paired']['uniform_star']['mean_regret_difference'] = (
        target['methods']['unequal_star']['mean_regret']
        - target['methods']['uniform_star']['mean_regret']
    )
    negative = next(cell for cell in report['cells'] if cell['groups'] == 8
                    and cell['logical_budget'] == 8208 and cell['condition'] == 'all_negative')
    negative['methods']['point_uniform']['mean_gain'] = 0
    with pytest.raises(ValueError, match='negative-gain'):
        insert.render(report)
    report['cells'] = [cell for cell in report['cells'] if cell is not target]
    with pytest.raises(ValueError, match='missing'):
        insert.render(report)

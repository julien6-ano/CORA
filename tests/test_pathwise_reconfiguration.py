import numpy as np
import pytest

from cora.reconfiguration.paths import Edge
from cora.reconfiguration.pathwise import path_catalogue, propose_path


PATHS = [[0], [0, 1], [0, 2], [0, 1, 3], [0, 2, 3]]
EDGES = [Edge(0, 1, .01), Edge(0, 2, .01), Edge(1, 3, .01), Edge(2, 3, .01)]
FEATURES = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0],
                     [1, 1, 1, 1], [1, 1, 1, -1]], dtype=float)


def test_routes_with_same_terminal_remain_distinct_and_costed():
    catalogue = path_catalogue(PATHS, EDGES, 0)
    assert catalogue['paths'][3]['terminal'] == catalogue['paths'][4]['terminal'] == 3
    assert catalogue['paths'][3]['states'] != catalogue['paths'][4]['states']
    assert catalogue['paths'][3]['cost'] == pytest.approx(.02)
    assert catalogue['baseline'] == 0
    with pytest.raises(ValueError, match='inadmissible'):
        path_catalogue([[0], [0, 3]], EDGES, 0)


def test_path_specific_interaction_changes_decision_without_terminal_equivalence():
    values = np.array([0., .1, .2, .5, .1])
    result = propose_path(FEATURES, PATHS, EDGES, 0, [0, 1, 2, 3], values[:4],
                          [0., 0., 0., 0.], 0.)
    assert result['selected_path_index'] == 3
    assert result['selected_path']['states'] == [0, 1, 3]
    assert result['intervals'][4]['lower'] == pytest.approx(.08)
    assert not result['adoption_authorized']


def test_incompatible_path_data_falls_back_to_no_edit():
    values = [0., .1, .2, .5, 9.]
    result = propose_path(FEATURES, PATHS, EDGES, 0, list(range(5)), values, [0.]*5, 0.)
    assert result['model_status'] == 'inconsistent_model'
    assert result['selected_path_index'] == 0

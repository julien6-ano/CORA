import json
import numpy as np
import pytest

from cora.reconfiguration.characterization_protocol import catalogue
from cora.reconfiguration.prospective import analyze_scene
from cora.reconfiguration.prospective_jaxnav import scene_from_record, swap_paths
from cora.server.storage import digest


def sealed_scene(folder):
    states = [list(s) for s in catalogue()]
    paths = swap_paths(states)
    row = {"format": "cora-conditioned-native-v1", "scene": "shared", "blocks": 2,
           "seed": 7000001, "role": "pilot", "fingerprint": "x", "states": states,
           "values": list(np.arange(len(states), dtype=float)), "costs": paths["costs"].tolist()}
    folder.mkdir()
    (folder / "values.json").write_text(json.dumps(row))
    (folder / "COMPLETED.json").write_text(json.dumps({
        "format": "cora-conditioned-native-v1", **{key: row[key] for key in
            ("scene", "blocks", "seed", "role", "fingerprint")},
        "files": {"values.json": digest(folder / "values.json")},
    }))
    return folder


def test_catalogue_paths_are_admissible_single_swaps():
    states = catalogue()
    paths = swap_paths(states)
    assert len(states) == 20
    assert len(paths["reachable"]) == len(states)
    for i, path in enumerate(paths["plans"]):
        assert path[0] == 0 and path[-1] == i
        assert paths["costs"][i] == pytest.approx((len(path)-1)*.01)
        for a, b in zip(path, path[1:]):
            assert sum(x != y for x, y in zip(states[a], states[b])) == 1


def test_scene_uses_fixed_prefix_and_reports_assumptions(tmp_path):
    scene = scene_from_record(sealed_scene(tmp_path / "scene"), access="restricted",
                              prefix=8, structural_bound=.4)
    assert scene["format"] == "cora-prospective-scene-v1"
    assert len(scene["experiments"]) == 8
    assert scene["experiments"][0] == 0
    assert scene["means"] == [scene["reference_means"][i] for i in scene["experiments"]]
    assert scene["radii"] == [0.] * 8
    assert [0, 1] not in [scene["states"][i] for i in scene["accessible"]]
    assert [1, 0] not in [scene["states"][i] for i in scene["accessible"]]
    assert "assumed" in scene["assumptions"]["H3"]
    assert "not executed" in scene["assumptions"]["H1"]
    assert scene["metadata"]["original_costs_are_graph_shortest"]


def test_tampering_and_bad_configuration_are_rejected(tmp_path):
    folder = sealed_scene(tmp_path / "scene")
    with pytest.raises(ValueError):
        scene_from_record(folder, access="restricted", prefix=100, structural_bound=.1)
    with pytest.raises(ValueError):
        scene_from_record(folder, access="full", prefix=4, structural_bound=float("nan"))
    (folder / "values.json").write_text("{}")
    with pytest.raises(ValueError, match="modified"):
        scene_from_record(folder, access="full", prefix=4, structural_bound=.1)


@pytest.mark.parametrize("access", ["full", "restricted"])
def test_common_analysis_accepts_adapter_scene(tmp_path, access):
    scene = scene_from_record(sealed_scene(tmp_path / "scene"), access=access,
                              prefix=8, structural_bound=.4)
    result = analyze_scene(scene)
    assert set(result["evaluation"]["C3"]) == {
        "cora", "status_quo", "best_observed", "point_estimate", "best_observed_mean"}
    assert result["evaluation"]["C2"]["simultaneous_coverage_class"] in {
        "covered", "violated", "uncertain"}
    assert not result["selection"]["adoption_authorized"]

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import replay_brasier_loo_predictable as module


def rows():
    result = []
    for seed, upper in [(10, .1), (11, .2), (12, .3), (13, .4)]:
        result.append({'context': 'forecast_day', 'scene_seed': seed, 'status': 'ok',
                       'bernstein': {'upper': upper}, 'predictable': {'upper': upper / 2}})
    return result


def test_leave_one_out_excludes_target_and_other_context():
    scores = rows() + [{'context': 'open_season', 'scene_seed': 99, 'status': 'ok',
                        'bernstein': {'upper': .99}, 'predictable': {'upper': .99}}]
    eta, peers = module.leave_one_out_eta(scores, 'forecast_day', 13, 'bernstein')
    assert eta == .3 and set(peers) == {10, 11, 12} and 13 not in peers
    eta, _ = module.leave_one_out_eta(scores, 'forecast_day', 10, 'predictable')
    assert eta == .2


def test_missing_duplicate_or_failed_peers_are_not_dropped():
    scores = rows()
    with pytest.raises(ValueError, match='duplicate'):
        module.leave_one_out_eta(scores + [scores[0]], 'forecast_day', 10, 'bernstein')
    with pytest.raises(ValueError, match='three successful'):
        module.leave_one_out_eta(scores[:-1], 'forecast_day', 10, 'bernstein')
    scores[1]['status'] = 'failed'
    with pytest.raises(ValueError, match='three successful'):
        module.leave_one_out_eta(scores, 'forecast_day', 10, 'bernstein')


@pytest.mark.parametrize('method', ['bernstein', 'predictable'])
def test_proposals_are_numerical_only(method):
    catalogue = {'features': [[1., 0.], [1., 1.]], 'costs': [0., .1],
                 'baseline': 0, 'targets': [0, 1], 'experiments': [0, 1]}
    manifest = {'baseline': 0, 'experiment_ids': [0, 1]}
    result = module.propose(catalogue, manifest, np.full((2, 64), .5), [0, 1], .1, method, .01)
    assert result['retains_status_quo'] and not result['adoption_authorized']
    assert result['best_untested_lower'] is None
    with pytest.raises(ValueError, match='identities'):
        module.propose(catalogue, manifest, np.full((2, 64), .5), [1, 0], .1, method, .01)


def test_cli_refuses_archived_output(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['replay', '--archive-root', str(tmp_path),
                                     '--output', str(tmp_path / 'result.json')])
    with pytest.raises(ValueError, match='outside archived'):
        module.main()
    assert not (tmp_path / 'result.json').exists()


def test_full_loo_excludes_heldout_and_splits_reference_and_decision_risks(tmp_path, monkeypatch):
    seeds = [10, 11, 12, 13]
    monkeypatch.setattr(module, 'SEEDS', {'forecast_day': seeds})
    monkeypatch.setattr(module, 'PREFIXES', (4096,))
    monkeypatch.setattr(module, 'audit', lambda root: {'verified_prefixes': [
        {'context': 'forecast_day', 'seed': seed, 'prefix': 4096} for seed in seeds]})
    ref_deltas, decision_deltas = [], []
    def fake_score(features, refs, baseline, delta, method):
        ref_deltas.append(delta)
        return {'lower': 0., 'upper': float(refs[0, 0]), 'point': 0., 'numerical_tolerance': 0.}
    def fake_propose(catalogue, manifest, observations, ids, eta, method, delta):
        decision_deltas.append(delta)
        return {'proposed_index': 0, 'retains_status_quo': True, 'untested': False,
                'lower': 0., 'bias_amplification': 0., 'best_untested_lower': None,
                'positive_untested_count': 0, 'adoption_authorized': False}
    monkeypatch.setattr(module, 'paired_minimax_residual_bounds', fake_score)
    monkeypatch.setattr(module, 'propose', fake_propose)
    catalogs = {'seeds': {'forecast_day': seeds}, 'items': []}
    for seed in seeds:
        folder = tmp_path / 'units' / str(seed)
        folder.mkdir(parents=True)
        (folder / 'manifest.json').write_text(json.dumps({'baseline': 0}))
        np.savez_compressed(folder / 'prefix-4096.npz', reference_indices=[0, 1],
            reference_normalized_return=np.full((2, 4096), seed / 100),
            observations_indices=[0], observations_normalized_return=np.zeros((1, 4096)))
        catalogs['items'].append({'context': 'forecast_day', 'scene_seed': seed,
                                  'features': [[1., 0.], [1., 1.]], 'baseline': 0})
    result = module.replay(tmp_path, catalogs)
    assert result['score_failures'] == result['decision_failures'] == 0
    assert ref_deltas == pytest.approx([.01 / 8] * 8)
    assert decision_deltas == pytest.approx([.04 / 16] * 16)
    assert result['evaluation_reference_delta_per_scene'] == pytest.approx(.01 / 4)
    for row in result['decisions']:
        assert row['scene_seed'] not in row['calibration_scene_seeds']
        assert len(row['calibration_scene_seeds']) == 3
        assert row['eta'] == max(peer / 100 for peer in seeds if peer != row['scene_seed'])
        assert row['reference_lower_net_gain'] == row['reference_upper_net_gain'] == 0.

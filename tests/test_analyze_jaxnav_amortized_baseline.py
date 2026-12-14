import hashlib
import io
import json
import sys
import tarfile

import numpy as np
import pytest

from scripts.analyze_jaxnav_amortized_baseline import (
    _checked_file, _read_unit, _unit_map, _verify_tar_sources, costs_from_states, main, summarize_rows,
)


def rows():
    return [
        {'seed': 1, 'values': [0., 1., 3.], 'costs': [0., .5, 0.],
         'cora_index': 2, 'historical_regret': 0., 'max_probe_reference_error': 0.},
        {'seed': 2, 'values': [0., .8, 1.2], 'costs': [0., .5, 0.],
         'cora_index': 0, 'historical_regret': 1.2, 'max_probe_reference_error': 0.},
    ]


def test_paired_regret_uses_only_accessible_targets_for_baseline():
    result = summarize_rows(rows(), [0, 1], 0, context='isolated', cohort='deep',
                            calibration_scenes=2)
    assert result['scenes'] == 2
    assert result['records'][0]['best_accessible_index'] == 1
    assert result['records'][0]['cora_index'] == 2  # reachable but untestable
    assert result['records'][0]['difference'] == pytest.approx(-2.5)
    assert result['records'][1]['difference'] == pytest.approx(.3)
    assert result['cora_minus_best_accessible_mean_regret'] == pytest.approx(-1.1)
    assert result['comparison_counts_at_1e-6_tolerance'] == {
        'cora_lower_regret': 1, 'cora_higher_regret': 1}
    assert result['h3_calibration_return_count_per_context'] == 6
    assert result['cora_h3_returns_amortized_per_scene'] == '3'
    assert result['cora_known_data_per_scene_lower_bound'] == '15'
    assert result['family_size_for_two_cohorts_and_two_contexts'] == 4


def test_duplicate_scene_or_wrong_archived_regret_fails_closed():
    sample = rows()
    sample[1]['seed'] = 1
    with pytest.raises(ValueError, match='duplicate'):
        summarize_rows(sample, [0, 1], 0, context='isolated', cohort='deep', calibration_scenes=2)
    sample = rows()
    sample[0]['historical_regret'] = 1
    with pytest.raises(ValueError, match='regret disagrees'):
        summarize_rows(sample, [0, 1], 0, context='isolated', cohort='deep', calibration_scenes=2)


def test_costs_are_recomputed_on_the_declared_transition_graph():
    states = [[0, 0], [0, 1], [1, 0], [1, 1]]
    assert np.allclose(costs_from_states(states, 0), [0., .01, .01, .02], atol=1e-15, rtol=0.)
    with pytest.raises(ValueError, match='invalid'):
        costs_from_states([[0, 0], [0, 0]], 0)
    with pytest.raises(ValueError, match='not reachable'):
        costs_from_states([[0, 0], [4, 4]], 0)


def test_sealed_artifacts_and_snapshot_sources_must_match(tmp_path):
    path = tmp_path / 'record.json'
    path.write_text('safe')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {'files': {'record.json': digest}}
    assert _checked_file(tmp_path, manifest, 'record.json') == path.resolve()
    path.write_text('altered')
    with pytest.raises(ValueError, match='hash mismatch'):
        _checked_file(tmp_path, manifest, 'record.json')
    with pytest.raises(ValueError, match='unsafe'):
        _checked_file(tmp_path, {'files': {}}, '../outside')
    archive_path = tmp_path / 'snapshot.tar.gz'
    with tarfile.open(archive_path, 'w:gz') as archive:
        payload = b'contents'
        member = tarfile.TarInfo('src/example.py')
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))
    _verify_tar_sources(archive_path, {'src/example.py': hashlib.sha256(b'contents').hexdigest()})
    with pytest.raises(ValueError, match='hash mismatch'):
        _verify_tar_sources(archive_path, {'src/example.py': '0' * 64})


def test_cli_refuses_to_write_into_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['analysis', '--root', str(tmp_path),
                        '--external-root', str(tmp_path / 'external'), '--external-seal', 'unused',
                        '--output', str(tmp_path / 'report.json')])
    with pytest.raises(ValueError, match='outside archived'):
        main()
    assert not (tmp_path / 'report.json').exists()


def test_archived_unit_must_reference_the_frozen_protocol(tmp_path):
    folder = tmp_path / '5/units/jaxnav-7'
    folder.mkdir(parents=True)
    status = {'seed': 7, 'domain': 'jaxnav', 'status': 'complete',
              'source_integrity_after_execution': 'verified', 'seal_sha256': 'seal',
              'protocol_sha256': 'expected-protocol'}
    path = folder / 'status.json'
    path.write_text(json.dumps(status))
    assert _unit_map(tmp_path, [7], 'seal', 'expected-protocol')[7] == folder
    status['protocol_sha256'] = 'other-protocol'
    path.write_text(json.dumps(status))
    with pytest.raises(ValueError, match='invalid'):
        _unit_map(tmp_path, [7], 'seal', 'expected-protocol')


def _synthetic_archived_unit(folder):
    states = [[i, j] for i in range(2) for j in range(6)] + [[i, j] for i in range(2, 6) for j in range(2)]
    accessible = [i for i, state in enumerate(states) if tuple(state) not in {(0, 1), (1, 0)}]
    chosen_probes = sorted(accessible[:12])
    counts = [int(i in chosen_probes) for i in range(20)]
    values = np.arange(20, dtype=float) / 10
    costs = costs_from_states(states, 0)
    plans, result, arrays = {}, {}, {}
    for context in ('isolated', 'shared'):
        plans[context] = {'states': states, 'accessible': accessible, 'baseline': 0,
                          'targets': list(range(20)), 'plan': {'decision': counts}}
        raw = {'format': 'cora-conditioned-native-v1', 'scene': context, 'seed': 7,
               'blocks': 2, 'states': states, 'values': values.tolist(), 'costs': costs.tolist()}
        raw_path = folder / f'jaxnav_raw/{context}_2/seed_7.json'
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(json.dumps(raw))
        prefix = f'{context}__restricted__decision'
        arrays[prefix + '__indices'] = np.asarray(chosen_probes)
        arrays[prefix + '__returns'] = values[chosen_probes]
        view = {'counts': counts, 'budget': 12, 'experiments': chosen_probes,
                'means': values[chosen_probes].tolist(),
                'selection': {'conditioned': 4, 'affine': 4},
                'scores': {'conditioned': {'selected': 4, 'regret_reference_point': 0.}}}
        result[context] = {'reference': values.tolist(), 'physical_reference_rollouts': 20,
                           'views': {'restricted': {'decision': view}}}
    np.savez_compressed(folder / 'physical_probes.npz', **arrays)
    (folder / 'results.json').write_text(json.dumps(result))
    _seal_selected_files(folder)
    return plans


def _seal_selected_files(folder):
    files = ['results.json', 'physical_probes.npz'] + [
        f'jaxnav_raw/{context}_2/seed_7.json' for context in ('isolated', 'shared')]
    manifest = {'files': {name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                          for name in files}}
    (folder / 'manifest.json').write_text(json.dumps(manifest))


def test_archived_affine_and_conditioned_choices_must_match(tmp_path):
    plans = _synthetic_archived_unit(tmp_path)
    assert _read_unit(tmp_path, 7, plans, check_decisions=True)['isolated']['cora_index'] == 4
    result_path = tmp_path / 'results.json'
    result = json.loads(result_path.read_text())
    result['isolated']['views']['restricted']['decision']['selection']['affine'] = 5
    result_path.write_text(json.dumps(result))
    _seal_selected_files(tmp_path)  # matching local hashes do not hide semantic inconsistency
    with pytest.raises(ValueError, match='affine/conditioned proposals disagree'):
        _read_unit(tmp_path, 7, plans, check_decisions=True)

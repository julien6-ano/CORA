import hashlib
import json
from pathlib import Path

import pytest

from scripts import collect_jaxnav_h3_catalog as collector


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def snapshot_fixture(root):
    sources = {
        'scripts/generate_icaps_conditioned_values.py': '# generator\n',
        'pyproject.toml': '[project]\nname="test"\n',
        'src/cora/reconfiguration/marginal_h3.py': '# score\n',
        'src/cora/example.py': '# native\n',
        'third_party/JaxMARL/jaxmarl/example.py': '# simulator\n',
    }
    hashes = {name: digest(write(root / name, value)) for name, value in sources.items()}
    states = [[i, 0] for i in range(20)]
    plan = lambda context: {'states': states, 'features': [[1., float(i)] for i in range(20)],
                            'targets': list(range(20)), 'baseline': 0, 'domain': 'jaxnav',
                            'context': context, 'access': 'full'}
    protocol = {'plans': {f'jaxnav/{c}/full': plan(c) for c in collector.CONTEXTS},
                'horizon': 120, 'jaxnav_gamma': .99}
    protocol_path = write(root / 'configs/protocol.json', json.dumps(protocol))
    seal = {'protocol': 'configs/protocol.json', 'protocol_sha256': digest(protocol_path),
            'source_hashes': hashes, 'assessment_seeds': [11, 12],
            'assessment_seeds_by_domain': {'jaxnav': [11, 12]}}
    seal_path = write(root / 'configs/seal.json', json.dumps(seal))
    return seal_path, protocol


def catalog_fixture(root, context='isolated', seed=11):
    target = root / f'{context}_2' / f'seed_{seed}'
    states = [[i, 0] for i in range(20)]
    record = {'format': 'cora-conditioned-native-v1', 'fingerprint': 'frozen',
              'scene': context, 'seed': seed, 'blocks': 2, 'role': 'pilot',
              'reference_only': True, 'states': states, 'values': list(range(20)),
              'costs': [i / 100 for i in range(20)]}
    value_path = write(target / 'values.json', json.dumps(record))
    write(target.parent / f'seed_{seed}.json', json.dumps(record))
    completion = {'format': 'cora-conditioned-native-v1', 'fingerprint': 'frozen',
                  'scene': context, 'seed': seed, 'blocks': 2, 'role': 'pilot', 'episodes': 20,
                  'queries_to_selectors': 0, 'files': {'values.json': digest(value_path)}}
    write(target / 'COMPLETED.json', json.dumps(completion))
    return record, {'states': states, 'features': [[1., float(i)] for i in range(20)]}


def test_snapshot_refuses_changed_unsealed_or_out_of_scope_sources(tmp_path):
    seal_path, _ = snapshot_fixture(tmp_path)
    collector.checked_snapshot(tmp_path, seal_path, 11)
    with pytest.raises(ValueError, match='seed'):
        collector.checked_snapshot(tmp_path, seal_path, 13)
    extra = write(tmp_path / 'src/cora/unsealed.py', '# unexpected\n')
    with pytest.raises(ValueError, match='not sealed'):
        collector.checked_snapshot(tmp_path, seal_path, 11)
    extra.unlink()
    (tmp_path / 'src/cora/example.py').write_text('# changed\n')
    with pytest.raises(ValueError, match='integrity'):
        collector.checked_snapshot(tmp_path, seal_path, 11)


def test_catalogue_checks_all_states_values_and_archived_files(tmp_path):
    record, plan = catalog_fixture(tmp_path)
    got = collector.checked_catalog(tmp_path, 'isolated', 11, plan, 'frozen')
    assert got['episodes'] == 20
    assert collector.compare_record(got, record)['values_exactly_equal']
    wrong = dict(record, states=list(reversed(record['states'])))
    with pytest.raises(ValueError, match='states differ'):
        collector.compare_record(got, wrong)
    changed = dict(record, values=record['values'][:-1] + [99.])
    with pytest.raises(ValueError, match='beyond tolerance'):
        collector.compare_record(got, changed)
    (tmp_path / 'isolated_2/seed_11/values.json').write_text('{}')
    with pytest.raises(ValueError, match='integrity'):
        collector.checked_catalog(tmp_path, 'isolated', 11, plan, 'frozen')


def test_catalogue_rejects_nonfinite_values_and_selector_use(tmp_path):
    record, plan = catalog_fixture(tmp_path)
    target = tmp_path / 'isolated_2/seed_11'
    record['values'][0] = float('nan')
    value_path = write(target / 'values.json', json.dumps(record))
    write(target.parent / 'seed_11.json', json.dumps(record))
    completion = json.loads((target / 'COMPLETED.json').read_text())
    completion['files']['values.json'] = digest(value_path)
    write(target / 'COMPLETED.json', json.dumps(completion))
    with pytest.raises(ValueError, match='fixed plan'):
        collector.checked_catalog(tmp_path, 'isolated', 11, plan, 'frozen')
    record['values'][0] = 0.
    value_path = write(target / 'values.json', json.dumps(record))
    write(target.parent / 'seed_11.json', json.dumps(record))
    completion['files']['values.json'] = digest(value_path)
    completion['queries_to_selectors'] = 1
    write(target / 'COMPLETED.json', json.dumps(completion))
    with pytest.raises(ValueError, match='fixed plan'):
        collector.checked_catalog(tmp_path, 'isolated', 11, plan, 'frozen')


def test_catalogue_rejects_missing_value_digest_and_wrong_fingerprint(tmp_path):
    _, plan = catalog_fixture(tmp_path)
    target = tmp_path / 'isolated_2/seed_11'
    completion = json.loads((target / 'COMPLETED.json').read_text())
    completion['files'] = {'unrelated': '0' * 64}
    write(target / 'COMPLETED.json', json.dumps(completion))
    with pytest.raises(ValueError, match='missing from'):
        collector.checked_catalog(tmp_path, 'isolated', 11, plan, 'frozen')
    _, plan = catalog_fixture(tmp_path)
    with pytest.raises(ValueError, match='fixed plan'):
        collector.checked_catalog(tmp_path, 'isolated', 11, plan, 'other')


def test_root_completion_requires_both_values_and_scene_manifests(tmp_path):
    protocol = {'horizon': 120, 'jaxnav_gamma': .99}
    manifest = {'format': 'cora-conditioned-native-v1', 'fingerprint': 'frozen',
                'config': {'blocks': [2], 'scenes': ['isolated', 'shared'], 'seeds': [11],
                           'batch': 4, 'horizon': 120, 'gamma': .99, 'role': 'pilot'}}
    write(tmp_path / 'manifest.json', json.dumps(manifest))
    files = {'manifest.json': digest(tmp_path / 'manifest.json')}
    scenes = []
    for context in collector.CONTEXTS:
        scene = f'{context}_2/seed_11'
        scenes.append(scene)
        for name in ('values.json', 'COMPLETED.json'):
            path = write(tmp_path / scene / name, '{}')
            files[f'{scene}/{name}'] = digest(path)
    completed = {'format': 'cora-conditioned-native-v1', 'fingerprint': 'frozen',
                 'completed_scenes': scenes, 'files': files}
    write(tmp_path / 'COMPLETED.json', json.dumps(completed))
    assert collector.checked_root(tmp_path, 11, protocol) == 'frozen'
    del completed['files'][f'{scenes[1]}/values.json']
    write(tmp_path / 'COMPLETED.json', json.dumps(completed))
    with pytest.raises(ValueError, match='omits'):
        collector.checked_root(tmp_path, 11, protocol)


def test_child_environment_avoids_snapshot_bytecode_and_external_caches(tmp_path):
    snapshot, destination = tmp_path / 'snapshot', tmp_path / 'output'
    env = collector.child_environment(snapshot, destination)
    assert env['PYTHONDONTWRITEBYTECODE'] == '1'
    assert env['PYTHONPYCACHEPREFIX'] == str(destination / 'pycache')
    for key in ('TMPDIR', 'XDG_CACHE_HOME', 'MPLCONFIGDIR', 'JAX_COMPILATION_CACHE_DIR'):
        assert Path(env[key]).is_relative_to(destination)
    assert env['JAX_PLATFORMS'] == 'cpu'


def test_integrity_rejects_path_escape(tmp_path):
    outside = write(tmp_path.parent / 'unrelated-record.json', '{}')
    with pytest.raises(ValueError, match='unsafe'):
        collector.checked_files(tmp_path, {'../unrelated-record.json': digest(outside)})


def test_historical_score_replay_uses_the_same_features_and_seed_order(tmp_path):
    seal_path, protocol = snapshot_fixture(tmp_path)
    seal = json.loads(seal_path.read_text())
    final_protocol = write(tmp_path / 'configs/final_protocol.json', json.dumps(protocol))
    final = {'protocol': 'configs/final_protocol.json', 'protocol_sha256': digest(final_protocol),
             'calibration_seal_sha256': digest(seal_path),
             'calibration_bounds': {c: {'scores_upper': [.1, .2]} for c in collector.CONTEXTS}}
    final_path = write(tmp_path / 'configs/jaxnav_deep_final_seal.json', json.dumps(final))
    scores = {c: {'upper': .2} for c in collector.CONTEXTS}
    comparison, _, _ = collector.compare_historical_scores(tmp_path, 12, seal_path, seal, protocol, scores)
    assert all(v['absolute_difference'] == 0 for v in comparison.values())
    scores['shared']['upper'] = .3
    with pytest.raises(ValueError, match='score differs'):
        collector.compare_historical_scores(tmp_path, 12, seal_path, seal, protocol, scores)
    scores['shared']['upper'] = .2
    protocol['plans']['jaxnav/shared/full']['features'][0][0] = 9.
    with pytest.raises(ValueError, match='feature matrix'):
        collector.compare_historical_scores(tmp_path, 12, seal_path, seal, protocol, scores)
    final_path.unlink()


def test_failed_preflight_is_preserved_and_no_archive_is_written(tmp_path, monkeypatch):
    root = tmp_path / 'workspace'
    (root / 'experiments').mkdir(parents=True)
    snapshot = tmp_path / 'snapshot'
    seal_path, _ = snapshot_fixture(snapshot)
    (snapshot / 'src/cora/example.py').write_text('# damaged\n')
    monkeypatch.setattr(collector, 'ROOT', root)
    with pytest.raises(ValueError, match='integrity'):
        collector.run(11, seal_path, root / 'experiments/failed', snapshot=snapshot)
    status = json.loads((root / 'experiments/failed/status.json').read_text())
    assert status['status'] == 'failed'
    assert not (root / 'experiments/failed/jaxnav_raw').exists()
    with pytest.raises(ValueError, match='new directory'):
        collector.run(11, seal_path, root / 'outputs/forbidden', snapshot=snapshot)
    assert not (root / 'outputs/forbidden').exists()

import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import replay_brasier_paired_bound_net as module


def archive(tmp_path, name='src/example.py', payload=b'example'):
    path = tmp_path / 'snapshot.tar.gz'
    with tarfile.open(path, 'w:gz') as tar:
        info = tarfile.TarInfo(name)
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    state = {'snapshot_sha256': module.sha(path), 'source_hashes': {name: hashlib.sha256(payload).hexdigest()}}
    return path, state


def test_snapshot_integrity_and_unsafe_paths(tmp_path):
    path, state = archive(tmp_path)
    dest = tmp_path / 'dest'
    dest.mkdir()
    module.unpack_checked(path, state, dest)
    assert (dest / 'src/example.py').read_bytes() == b'example'
    state['source_hashes']['src/example.py'] = '0' * 64
    with pytest.raises(ValueError, match='source'):
        module.unpack_checked(path, state, tmp_path / 'dest2')
    path, state = archive(tmp_path, name='../escape')
    with pytest.raises(ValueError, match='unsafe'):
        module.unpack_checked(path, state, tmp_path / 'dest3')
    assert not (tmp_path / 'escape').exists()


def test_comparison_uses_costs_and_preserves_bank_alignment():
    values = np.vstack((np.full(512, .2), np.full(512, .9), np.full(512, .7)))
    result = module.compare_observations(values, np.array([3, 0, 1]), 3, [.8, .01, 0., 0.], .05)
    assert result['contrast_count'] == 2
    assert result['predictable_raw_positive'] >= result['predictable_net_positive']
    assert result['predictable_net_positive'] == 1
    with pytest.raises(ValueError, match='baseline'):
        module.compare_observations(values, np.array([3, 0, 1]), 3, [.8, .01, 0., .1], .05)


def test_snapshot_replay_refuses_mismatched_archived_net_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(module, 'SEEDS', {'forecast_day': [123]})
    monkeypatch.setattr(module, 'PREFIXES', (4,))
    monkeypatch.setattr(module, 'audit', lambda root: {'verified_prefixes': [
        {'context': 'forecast_day', 'seed': 123, 'prefix': 4}]})
    folder = tmp_path / 'units' / '123'
    folder.mkdir(parents=True)
    (folder / 'manifest.json').write_text(json.dumps({'baseline': 0, 'experiment_ids': [0, 1]}))
    (folder / 'prefix-4.json').write_text(json.dumps({'observations': {
        'net_signal_median': 999., 'positive_net_lcb_count': 0}}))
    np.savez_compressed(folder / 'prefix-4.npz', observations_indices=[0, 1],
                        observations_normalized_return=np.full((2, 4), .5))
    fake = {'seeds': {'forecast_day': [123]}, 'items': [{'context': 'forecast_day',
        'scene_seed': 123, 'baseline': 0, 'costs': [0., .1]}],
        'python': 'test', 'jax': 'test', 'numpy': 'test'}
    with pytest.raises(ValueError, match='net summary'):
        module.replay(tmp_path, fake)


def test_cli_refuses_writing_in_archive_root(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['replay', '--archive-root', str(tmp_path),
                                     '--output', str(tmp_path / 'result.json')])
    with pytest.raises(ValueError, match='outside archived'):
        module.main()
    assert not (tmp_path / 'result.json').exists()

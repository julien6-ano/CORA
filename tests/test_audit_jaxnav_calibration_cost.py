import hashlib
import json

import numpy as np
import pytest

from scripts import audit_jaxnav_calibration_cost as audit


def reference_and_probes(context='isolated', seed=11):
    reference = np.arange(20, dtype=float)
    result = {'reference': reference.tolist(), 'physical_reference_rollouts': 20,
              'physical_observation_rollouts': 72}
    raw = {'scene': context, 'seed': seed, 'role': 'pilot', 'reference_only': True,
           'values': reference.tolist()}
    completion = {'scene': context, 'seed': seed, 'role': 'pilot', 'episodes': 20,
                  'wall_seconds_this_session': 3., 'cpu_seconds_this_session': 6.}
    arrays = {}
    for access in audit.ACCESSES:
        for plan in audit.PLANS:
            prefix = f'{context}__{access}__{plan}'
            ids = np.arange(12, dtype=np.int32)
            arrays[prefix + '__indices'] = ids
            arrays[prefix + '__returns'] = reference[ids].copy()
    return result, raw, completion, arrays


def test_recorded_calls_and_distinct_organizations_are_separate():
    result, raw, completion, arrays = reference_and_probes()
    checked = audit.check_context('isolated', 11, result, raw, completion, arrays)
    assert checked['reference_rollouts'] == 20
    assert checked['probe_rollouts'] == 72
    assert checked['distinct_probed_organizations'] == 12
    # Six copies of the same deterministic plan are recorded as 72 calls,
    # not as 72 distinct organizations or independent statistical samples.


def test_reference_mismatch_and_changed_probe_are_rejected():
    result, raw, completion, arrays = reference_and_probes()
    raw['values'][0] = 99.
    with pytest.raises(ValueError, match='reference record'):
        audit.check_context('isolated', 11, result, raw, completion, arrays)
    result, raw, completion, arrays = reference_and_probes()
    arrays['isolated__full__decision__returns'][0] += .1
    with pytest.raises(ValueError, match='probe array'):
        audit.check_context('isolated', 11, result, raw, completion, arrays)
    result, raw, completion, arrays = reference_and_probes()
    arrays['isolated__full__decision__indices'][0] = 20
    with pytest.raises(ValueError, match='probe array'):
        audit.check_context('isolated', 11, result, raw, completion, arrays)


def test_probe_log_requires_unique_complete_spans():
    rows = [json.dumps({'context': ctx, 'seed': 11, 'rollouts': 72, 'wall_seconds': 5.})
            for ctx in audit.CONTEXTS]
    assert audit.probe_log('warning\n' + '\n'.join(rows), 11) == {'isolated': 5., 'shared': 5.}
    with pytest.raises(ValueError, match='missing'):
        audit.probe_log(rows[0], 11)
    with pytest.raises(ValueError, match='duplicate'):
        audit.probe_log('\n'.join(rows + rows[:1]), 11)
    with pytest.raises(ValueError, match='invalid'):
        audit.probe_log('\n'.join(rows).replace('5.0', 'NaN'), 11)


def test_gnu_time_parses_wall_cpu_and_refuses_failed_or_bad_records():
    text = ('User time (seconds): 42.77\nSystem time (seconds): 2.13\n'
            'Elapsed (wall clock) time (h:mm:ss or m:ss): 1:02.50\n'
            'Maximum resident set size (kbytes): 496852\nExit status: 0\n')
    assert audit.gnu_time(text) == {'wall_seconds': 62.5, 'user_cpu_seconds': 42.77,
                                    'system_cpu_seconds': 2.13, 'max_rss_kib': 496852}
    assert audit.gnu_time(text.replace('1:02.50', '1:02:03.5'))['wall_seconds'] == 3723.5
    with pytest.raises(ValueError, match='failed'):
        audit.gnu_time(text.replace('Exit status: 0', 'Exit status: 1'))
    with pytest.raises(ValueError, match='range'):
        audit.gnu_time(text.replace('1:02.50', '1:60.00'))
    with pytest.raises(ValueError, match='duplicate'):
        audit.gnu_time(text + 'User time (seconds): 1.0\n')


def test_manifest_refuses_tampering_and_path_escape(tmp_path):
    path = tmp_path / 'record.json'
    path.write_text('{}')
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {'files': {'record.json': checksum}}
    assert audit.sealed_file(tmp_path, manifest, 'record.json') == path.resolve()
    path.write_text('{"changed":true}')
    with pytest.raises(ValueError, match='modified'):
        audit.sealed_file(tmp_path, manifest, 'record.json')
    outside = tmp_path.parent / 'unrelated-record.json'
    outside.write_text('{}')
    with pytest.raises(ValueError, match='unsafe'):
        audit.sealed_file(tmp_path, {'files': {'../unrelated-record.json': checksum}}, '../unrelated-record.json')


def test_aggregation_does_not_count_shared_spans_as_elapsed_time():
    contexts = {ctx: {'reference_rollouts': 20, 'probe_rollouts': 72,
                      'reference_wall_seconds': 3., 'reference_cpu_seconds': 6.,
                      'probe_wall_seconds': 5.} for ctx in audit.CONTEXTS}
    units = [{'contexts': contexts, 'runner_wall_seconds': 27.,
              'parent_cpu_seconds': 1., 'child_cpu_seconds': 42.,
              'gnu_time': {'wall_seconds': 28., 'user_cpu_seconds': 42.,
                           'system_cpu_seconds': 2., 'max_rss_kib': 500}} for _ in range(2)]
    out = audit.aggregate(units)
    assert out['recorded_rollouts_both_contexts'] == 368
    assert out['contexts']['isolated']['probe_rollouts'] == 144
    assert out['runner_wall_sum_seconds'] == 54.
    assert out['runner_parent_cpu_sum_seconds'] == 2.
    assert out['runner_waited_child_cpu_sum_seconds'] == 84.
    assert out['gnu_wall_sum_seconds'] == 56.
    assert out['gnu_max_individual_rss_kib'] == 500
    assert not any('elapsed_campaign' in key for key in out)

import json

import pytest

from paper.icaps import generate_jaxnav_selector_isolation_pilot as generator


def report():
    return json.loads(generator.REPORT.read_text())


def test_text_uses_all_scene_medians_ranges_and_qualifies_the_comparison():
    data = report()
    output = generator.render(data)
    for context in ('isolated', 'shared'):
        for result in data['summary'][context]['methods'].values():
            median = result['median_of_scene_medians_wall_seconds']
            low, high = result['scene_medians_wall_range_seconds']
            assert f'{median:.5f} [{low:.5f},{high:.5f}]' in output
    for phrase in ('two archived scenes per context', 'three sequential timed runs per scene',
                   'not a confidence interval', 'sealed historical CORA code',
                   'These computations differ', 'calibration and oracle costs are excluded',
                   'does not compare end-to-end costs'):
        assert phrase in output
    assert output.endswith('\n')


def test_rejects_changed_protocol_or_inconsistent_summary():
    changed = report()
    changed['protocol']['measured_repetitions_per_method_and_scene'] = 1
    with pytest.raises(ValueError, match='protocol'):
        generator.render(changed)
    changed = report()
    changed['summary']['isolated']['methods']['cora']['median_of_scene_medians_wall_seconds'] = 99.
    with pytest.raises(ValueError, match='summary differs'):
        generator.render(changed)
    changed = report()
    changed['units'][0]['repetitions'][0]['measurements']['cora']['query_count'] = 11
    with pytest.raises(ValueError, match='query count'):
        generator.render(changed)


def test_refuses_changed_report_before_writing(monkeypatch, tmp_path):
    source = tmp_path / 'report.json'
    source.write_text('{}')
    output = tmp_path / 'output.tex'
    monkeypatch.setattr(generator, 'REPORT', source)
    monkeypatch.setattr(generator, 'OUTPUT', output)
    with pytest.raises(ValueError, match='fingerprint'):
        generator.main()
    assert not output.exists()

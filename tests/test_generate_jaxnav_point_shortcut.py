import json

import pytest

from paper.icaps import generate_jaxnav_point_shortcut as generator


def report():
    return json.loads(generator.REPORT.read_text())


def test_text_uses_paired_timings_and_states_the_limits():
    data = report()
    text = generator.render(data)
    for context in ('isolated', 'shared'):
        summary = data['summary'][context]
        assert f"{summary['median_full_seconds']:.5f}" in text
        assert f"{summary['median_shortcut_seconds']:.5f}" in text
    for phrase in ('same two archived scenes', 'not confidence intervals',
                   'only status and selection were checked against historical records',
                   'not the historical implementation', 'do not establish end-to-end cost'):
        assert phrase in text


def test_rejects_changed_timings_or_claimed_interval_match():
    data = report()
    data['summary']['isolated']['median_full_seconds'] = 999.
    with pytest.raises(ValueError, match='Summary differs'):
        generator.render(data)
    data = report()
    data['units'][0]['repetitions'][0]['max_absolute_bound_difference'] = .01
    with pytest.raises(ValueError, match='interval difference'):
        generator.render(data)
    data = report()
    data['units'][0]['archived_selection_matches'] = False
    with pytest.raises(ValueError, match='archived selection'):
        generator.render(data)


def test_refuses_changed_report_before_writing(monkeypatch, tmp_path):
    source = tmp_path/'report.json'
    source.write_text('{}')
    output = tmp_path/'output.tex'
    monkeypatch.setattr(generator, 'REPORT', source)
    monkeypatch.setattr(generator, 'OUTPUT', output)
    with pytest.raises(ValueError, match='fingerprint'):
        generator.main()
    assert not output.exists()

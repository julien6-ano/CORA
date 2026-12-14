import copy
import json

import pytest

from scripts import recheck_jaxnav_point_shortcut as recheck
from paper.icaps import generate_jaxnav_point_shortcut_recheck as generator


def report():
    return json.loads(generator.REPORT.read_text())


def test_summary_recomputes_all_saved_endpoints():
    data = report()
    assert recheck.summarize(data['units'], data['failures']) == data['summary']
    altered = copy.deepcopy(data)
    altered['units'][0]['intervals'][1]['shortcut_upper'] += .001
    with pytest.raises(ValueError, match='Different finite interval'):
        recheck.summarize(altered['units'], altered['failures'])
    altered = copy.deepcopy(data)
    altered['units'][0]['max_absolute_bound_difference'] = .001
    with pytest.raises(ValueError, match='Stored maximum'):
        recheck.summarize(altered['units'], altered['failures'])
    assert recheck.summarize(data['units'], [{'failure': 'preserved'}]) is None


def test_generated_text_reports_scope_and_rejects_tampering():
    data = report()
    text = generator.render(data)
    for phrase in ('first 10 archived scene seeds', '20 views', '400 intervals',
                   'historical interval endpoints were not checked',
                   'not an independent experiment', 'does not establish general numerical equivalence'):
        assert phrase in text
    data['units'][0]['archived_status_and_selection_match'] = False
    with pytest.raises(ValueError, match='archive match'):
        generator.render(data)


def test_generator_refuses_unpinned_report_before_writing(monkeypatch, tmp_path):
    source = tmp_path/'report.json'
    source.write_text('{}')
    output = tmp_path/'output.tex'
    monkeypatch.setattr(generator, 'REPORT', source)
    monkeypatch.setattr(generator, 'OUTPUT', output)
    with pytest.raises(ValueError, match='fingerprint'):
        generator.main()
    assert not output.exists()

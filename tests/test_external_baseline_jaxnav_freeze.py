import json
from pathlib import Path

import pytest
import freeze_external_baseline_jaxnav as freeze


def test_frozen_sources_precede_new_seedlist_and_exclude_historical(tmp_path, monkeypatch):
    root = tmp_path
    old = root/'old'; old.mkdir()
    (old/'jaxnav_deep_seedlist.json').write_text('[1, 2, 3]')
    (old/'jaxnav_deep_precalibration.json').write_text(json.dumps({'calibration_seeds':[1], 'final_seeds':[2,3]}))
    (old/'jaxnav_deep_final_protocol.json').write_text('{"plans": {}}')
    (old/'jaxnav_deep_final_seal.json').write_text('{}')
    scripts = root/'scripts'; scripts.mkdir()
    for name in ('external_baseline_jaxnav_grid5000.py', 'report_decision_probe_campaign.py', 'freeze_decision_probe_assessment.py'):
        (scripts/name).write_text(name)
    # The freezer itself must be inside the test root in the generated snapshot.
    fake_freezer=scripts/'freeze_external_baseline_jaxnav.py';fake_freezer.write_text('freezer')
    spec=root/'spec.json';spec.write_text(json.dumps({'analysis':{'primary':{'comparisons':['cora-rage']}}, 'cohort':{'scenes_per_context_target':20}}))
    analysis=scripts/'analysis.py';analysis.write_text('fixed analysis')
    monkeypatch.setattr(freeze, 'ROOT', root)
    monkeypatch.setattr(freeze, 'OLD', old)
    monkeypatch.setattr(freeze, 'PREFIX', root/'configs/external_baseline_jaxnav_v1')
    monkeypatch.setattr(freeze, '__file__', str(fake_freezer))
    monkeypatch.setattr(freeze, 'source_hashes', lambda: {'code.py':'a'*64})
    seen=[]
    def seeds(n):
        assert (root/'configs/external_baseline_jaxnav_v1_analysis_snapshot.tar.gz').exists()
        # Return a prior scene once, then fresh scenes: historical collision is excluded.
        values=([1]+list(range(10,10+n))) if not seen else list(range(100,100+n))
        seen.append(True)
        return values[:n]
    monkeypatch.setattr(freeze, 'new_seeds', seeds)
    freeze.freeze(spec, [str(analysis)], 20)
    result=json.loads((root/'configs/external_baseline_jaxnav_v1_seal.json').read_text())
    assert len(result['assessment_seeds']) == 20
    assert not set(result['assessment_seeds']) & {1,2,3}
    assert result['comparison_sources_sha256']['scripts/analysis.py'] == freeze.digest(analysis)
    assert result['comparison_spec_sha256'] == freeze.digest(spec)
    with pytest.raises(FileExistsError):
        freeze.freeze(spec, [str(analysis)], 20)


def test_transport_rejects_tampered_frozen_analysis(tmp_path, monkeypatch):
    import hashlib
    import external_baseline_jaxnav_grid5000 as transport
    root=tmp_path; monkeypatch.setattr(transport, 'ROOT', root)
    files={'analysis.py': b'original', 'spec.json': b'{}', 'snapshot.tar.gz': b'snapshot'}
    for path, data in files.items(): (root/path).write_bytes(data)
    h=lambda x: hashlib.sha256(files[x]).hexdigest()
    seal={'format':'cora-external-baseline-jaxnav-v1',
          'comparison_sources_sha256':{'analysis.py':h('analysis.py')},
          'comparison_spec':'spec.json','comparison_spec_sha256':h('spec.json'),
          'comparison_snapshot':'snapshot.tar.gz','comparison_snapshot_sha256':h('snapshot.tar.gz')}
    target=root/'seal.json';target.write_text(json.dumps(seal))
    transport.verify_comparison_seal(target)
    (root/'analysis.py').write_text('tampered')
    with pytest.raises(ValueError,match='changed'):
        transport.verify_comparison_seal(target)

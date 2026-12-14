import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import audit_brasier_precision_prefix_pilot as audit
from cora.reconfiguration.paired_concentration import paired_intervals
from run_brasier_precision_prefix_pilot import SEEDS


def test_frozen_development_seeds_and_episodes_are_distinct():
    from cora.reconfiguration.prospective_brasier import partition_seeds
    all_scenes = [s for values in SEEDS.values() for s in values]
    assert len(set(all_scenes)) == 8
    for context,seeds in SEEDS.items():
        for seed in seeds:
            partitions=partition_seeds(seed, context, {'calibration':1,'observations':4096,'reference':4096})
            keys=sum(partitions.values(),[])
            assert len(keys)==len(set(keys))


def test_audit_recomputes_summary_and_detects_corrupted_bank(tmp_path):
    seed=SEEDS['forecast_day'][0];p=tmp_path/'units'/str(seed);p.mkdir(parents=True)
    meta={'context':'forecast_day','scene_seed':seed,'prefixes':[256,1024,4096],
          'baseline':0,'episode_keys':{'calibration':[1],'observations':[2], 'reference':[3]}}
    (p/'manifest.json').write_text(json.dumps(meta))
    data={'observations_normalized_return':np.full((11,256),.5),'observations_indices':np.arange(11),
          'reference_normalized_return':np.full((36,256),.5),'reference_indices':np.arange(36)}
    target=p/'prefix-256.npz';np.savez_compressed(target,**data)
    report={'n':256,'total_wall_seconds':1.,'max_rss_kib':1,'array_sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
    for part in ('observations','reference'):
        band=paired_intervals(data[part+'_normalized_return'],0)
        report[part]={'bernstein_radius_median':float(np.median(band['radius'])),
                      'absolute_signal_median':0.,'net_signal_median':0.,'positive_net_lcb_count':0}
    (p/'prefix-256.json').write_text(json.dumps(report))
    result=audit.audit(tmp_path)
    assert len(result['verified_prefixes'])==1
    target.write_bytes(b'changed')
    with pytest.raises(ValueError,match='integrity'):
        audit.audit(tmp_path)

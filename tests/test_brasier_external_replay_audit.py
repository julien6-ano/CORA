import hashlib,json
import numpy as np
import pytest
from audit_brasier_external_replay import compare


def make_unit(path,values):
    path.mkdir();np.savez_compressed(path/'banks.npz',observations_normalized_return=values,reference_indices=np.arange(3))
    digest=hashlib.sha256((path/'banks.npz').read_bytes()).hexdigest()
    m={'status':'complete','context':'forecast_day','seed':42,'protocol_sha256':'p',
       'experiments':[0,1],'baseline':0,'features':[[1.]],'states':[[0]],'targets':[0],
       'assignments':[[0]],'episode_keys':{'observations':[1],'reference':[2]},'costs':[0.],
       'support':[-1.,0.],'bank_sha256':digest}
    (path/'manifest.json').write_text(json.dumps(m))


def test_frozen_replay_accepts_rounding_and_detects_mismatch(tmp_path):
    snapshot=tmp_path/'snapshot';snapshot.write_bytes(b'correct snapshot');sha=hashlib.sha256(snapshot.read_bytes()).hexdigest()
    a=tmp_path/'a';b=tmp_path/'b';make_unit(a,np.array([.5,.75]));make_unit(b,np.array([.5,.75+1e-8]))
    assert compare(a,b,snapshot,sha,tmp_path/'pass.json')['status']=='pass'
    with pytest.raises(ValueError):compare(a,b,snapshot,sha,tmp_path/'fail.json',tolerance=1e-10)
    assert json.loads((tmp_path/'fail.json').read_text())['status']=='fail'
    with pytest.raises(ValueError):compare(a,b,snapshot,'wrong',tmp_path/'invalid.json')

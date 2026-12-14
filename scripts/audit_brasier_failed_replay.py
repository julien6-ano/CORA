#!/usr/bin/env python3
"""Read-only full-bank replay audit when both workers failed after NPZ writing.

The first SHA values are computed after the serialization failure. This does
not imply either worker produced an attested manifest or completed normally.
"""
from __future__ import annotations
import argparse,hashlib,json,zipfile
from pathlib import Path
import numpy as np


def digest(path):
    with Path(path).open('rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def compare(replay,original,replay_stderr,original_stderr,snapshot,expected_snapshot,output,tolerance=1e-6):
    replay,original=Path(replay),Path(original);output=Path(output)
    if output.exists():raise ValueError('Refusing to overwrite audit')
    if digest(snapshot)!=expected_snapshot:raise ValueError('Snapshot does not match frozen source')
    for unit,err in ((replay,Path(replay_stderr)),(original,Path(original_stderr))):
        if (unit/'manifest.json').exists():raise ValueError('This audit only handles absent worker manifests')
        if 'Object of type int64 is not JSON serializable' not in err.read_text():raise ValueError('Unexpected worker failure')
        with zipfile.ZipFile(unit/'banks.npz') as z:
            if z.testzip() is not None:raise ValueError('Archive CRC failed')
    checks={};max_error={}
    with np.load(replay/'banks.npz',allow_pickle=False) as a,np.load(original/'banks.npz',allow_pickle=False) as b:
        required={'observations_indices','reference_indices','observations_normalized_return','reference_normalized_return'}
        expected_shapes={'observations_indices':(11,), 'reference_indices':(36,),
                         'observations_normalized_return':(11,2816), 'reference_normalized_return':(36,4096)}
        checks['fields']=set(a.files)==set(b.files)==required
        for name in sorted(required&set(a.files)&set(b.files)):
            x,y=a[name],b[name];checks[name+'_shape']=x.shape==y.shape==expected_shapes[name]
            if not checks[name+'_shape']:continue
            checks[name+'_finite']=bool(np.isfinite(x).all() and np.isfinite(y).all())
            if not checks[name+'_finite']:continue
            if name.endswith('_indices'):
                checks[name+'_matches']=bool(np.array_equal(x,y))
            else:
                checks[name+'_support']=bool(np.all((x>=0)&(x<=1)) and np.all((y>=0)&(y<=1)))
                err=float(np.max(np.abs(x.astype(np.float64)-y.astype(np.float64)),initial=0))
                max_error[name]=err;checks[name+'_matches']=err<=tolerance
    result={'status':'pass' if checks and all(checks.values()) else 'fail','tolerance':tolerance,'snapshot_sha256':expected_snapshot,
            'checks':checks,'array_max_absolute_difference':max_error,
            'replay_bank_sha256_post_error':digest(replay/'banks.npz'),'original_bank_sha256_post_error':digest(original/'banks.npz'),
            'replay_stderr_sha256':digest(replay_stderr),'original_stderr_sha256':digest(original_stderr),
            'limitations':['Both workers failed to serialize their manifests; no producer-side per-bank hashes exist.',
                'Hash receipts were generated after failure; equality is not a new independent territory.',
                'Reproduction audit only: no performance statistic or method decision calculated.']}
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if result['status']!='pass':raise ValueError('Bank replay differs; audit retained')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--replay',required=True,type=Path);p.add_argument('--original',required=True,type=Path)
    p.add_argument('--replay-stderr',required=True,type=Path);p.add_argument('--original-stderr',required=True,type=Path)
    p.add_argument('--snapshot',required=True,type=Path);p.add_argument('--expected-snapshot',required=True);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();print(json.dumps(compare(a.replay,a.original,a.replay_stderr,a.original_stderr,a.snapshot,a.expected_snapshot,a.output),indent=2))

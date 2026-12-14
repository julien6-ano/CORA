#!/usr/bin/env python3
"""Compare a full independently executed unit with its frozen archive."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def compare(replayed,original,snapshot,expected_snapshot,output,tolerance=1e-6):
    replayed=Path(replayed);original=Path(original);output=Path(output)
    if output.exists():raise ValueError('Refusing to overwrite audit')
    if digest(snapshot)!=expected_snapshot:raise ValueError('Source snapshot hash mismatch')
    ma=json.loads((replayed/'manifest.json').read_text());mb=json.loads((original/'manifest.json').read_text())
    checks={}
    for key in ('status','context','seed','protocol_sha256','experiments','baseline','features','states','targets','assignments','episode_keys'):
        checks[key]=ma[key]==mb[key]
    checks['costs']=bool(np.allclose(ma['costs'],mb['costs'],atol=1e-12,rtol=0))
    checks['support']=bool(np.allclose(ma['support'],mb['support'],atol=1e-12,rtol=0))
    checks['replay_bank_hash']=digest(replayed/'banks.npz')==ma['bank_sha256']
    checks['original_bank_hash']=digest(original/'banks.npz')==mb['bank_sha256']
    maxerr={}
    with np.load(replayed/'banks.npz',allow_pickle=False) as a,np.load(original/'banks.npz',allow_pickle=False) as b:
        checks['array_fields']=set(a.files)==set(b.files)
        for name in sorted(set(a.files)&set(b.files)):
            aa,bb=a[name],b[name]
            checks[name+'_shape']=aa.shape==bb.shape
            if aa.shape!=bb.shape:continue
            if not np.isfinite(aa).all() or not np.isfinite(bb).all():
                checks[name+'_finite']=False;continue
            error=float(np.max(np.abs(aa-bb),initial=0));maxerr[name]=error
            checks[name+'_match']=error<=tolerance
    result={'status':'pass' if all(checks.values()) else 'fail','tolerance':tolerance,'snapshot_sha256':expected_snapshot,
            'note':'One complete territory replayed from the same frozen source and keys; replay verifies reproducibility, not independent evidence.',
            'checks':checks,'array_max_absolute_difference':maxerr}
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if result['status']!='pass':raise ValueError('Replayed unit disagrees; see recorded audit')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--replayed',required=True,type=Path);p.add_argument('--original',required=True,type=Path)
    p.add_argument('--snapshot',required=True,type=Path);p.add_argument('--expected-snapshot',required=True);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();print(json.dumps(compare(a.replayed,a.original,a.snapshot,a.expected_snapshot,a.output),indent=2))

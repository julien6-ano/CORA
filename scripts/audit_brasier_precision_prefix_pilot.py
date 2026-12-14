#!/usr/bin/env python3
"""Recompute paired summaries and check identities in retrieved pilot prefixes."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from cora.reconfiguration.paired_concentration import paired_intervals
from run_brasier_precision_prefix_pilot import SEEDS, PREFIXES


def audit(root):
    root=Path(root); groups={c:{} for c in SEEDS}; checked=[]
    for context,seeds in SEEDS.items():
        for seed in seeds:
            folder=root/'units'/str(seed)
            if not (folder/'manifest.json').exists():continue
            meta=json.loads((folder/'manifest.json').read_text())
            if meta['context']!=context or meta['scene_seed']!=seed or tuple(meta['prefixes'])!=PREFIXES:
                raise ValueError('Pilot identity mismatch')
            prior={}
            keysets=[set(x) for x in meta['episode_keys'].values()]
            if sum(map(len,keysets))!=len(set.union(*keysets)):raise ValueError('Key collision')
            for n in PREFIXES:
                info=folder/f'prefix-{n}.json';array=folder/f'prefix-{n}.npz'
                if not info.exists() or not array.exists():continue
                report=json.loads(info.read_text())
                if hashlib.sha256(array.read_bytes()).hexdigest()!=report['array_sha256'] or report['n']!=n:
                    raise ValueError('Prefix integrity mismatch')
                with np.load(array) as data:
                    for part in ('observations','reference'):
                        y=data[part+'_normalized_return'];ids=data[part+'_indices']
                        expected_count=11 if part=='observations' else 36
                        if y.shape!=(expected_count,n) or len(set(ids))!=expected_count or not np.isfinite(y).all() or np.any((y<0)|(y>1)):
                            raise ValueError('Unexpected return support or dimensions')
                        if part in prior and not np.array_equal(prior[part],y[:,:prior[part].shape[1]]):raise ValueError('Earlier prefix changed')
                        baseline=np.flatnonzero(ids==meta['baseline'])
                        if len(baseline)!=1:raise ValueError('Invalid baseline')
                        band=paired_intervals(y,int(baseline[0]),delta=.05)
                        summary=report[part]
                        for key,actual in [('bernstein_radius_median',np.median(band['radius'])),
                                           ('absolute_signal_median',np.median(np.abs(band['mean'])))]:
                            if not np.isclose(summary[key],actual,atol=1e-14,rtol=1e-12):raise ValueError('Summary differs: '+key)
                        prior[part]=y.copy()
                groups[context].setdefault(n,[]).append(report)
                checked.append({'context':context,'seed':seed,'prefix':n})
    summaries={}
    for context,by_prefix in groups.items():
        summaries[context]={}
        for n,reports in by_prefix.items():
            summary={'territories':len(reports),'median_wall_seconds':float(np.median([r['total_wall_seconds'] for r in reports])),
                     'max_rss_kib':max(r['max_rss_kib'] for r in reports)}
            for part in ('observations','reference'):
                summary[part]={key:float(np.median([r[part][key] for r in reports])) for key in ('bernstein_radius_median','absolute_signal_median','net_signal_median')}
                summary[part]['positive_net_lcb_total']=sum(r[part]['positive_net_lcb_count'] for r in reports)
            summaries[context][str(n)]=summary
    return {'verified_prefixes':checked,'summaries':summaries,
            'caveats':['Development only; no confirmatory inference.',
                       'Banks are independent across observation and reference keys; shared keys pair organizations within a bank.',
                       'Sample sizes and families are fixed; each prefix has its own 5% union bound; no simultaneous guarantee across prefixes.',
                       'Pilot reference may be used for diagnostics, never for final selection.',
                       'Audit recomputes radii and raw contrasts but does not independently reconstruct costs or prove simulator assumptions.']}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    x=audit(a.input);a.output.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');print(json.dumps(x,indent=2,allow_nan=False))

#!/usr/bin/env python3
"""Independent audit of final unit identities, raw episode banks, and budgets.

This extra verifier never alters the frozen reporting script. It checks all
actual episode arrays against saved means and allocations, detects missing or
duplicate views, and verifies all file digests. It does not validate H3 or H4.
"""
from collections import Counter
import argparse
import json
from pathlib import Path
import numpy as np

from run_decision_probe_campaign import digest, METHODS, ROOT
from cora.reconfiguration.prospective_brasier import partition_seeds
from cora.reconfiguration.prospective_jaxnav import swap_paths


def audit_unit(folder,seal,seal_hash,domain,seed):
    status=json.loads((folder/'status.json').read_text())
    if (status['status']!='complete' or status['domain']!=domain or status['seed']!=seed
        or status['seal_sha256']!=seal_hash or status.get('source_integrity_after_execution')!='verified'):
        raise ValueError(f'Bad status or seal: {folder}')
    manifest=json.loads((folder/'manifest.json').read_text())
    if 'results.json' not in manifest['files']:raise ValueError('Unsealed results')
    for name,expected in manifest['files'].items():
        path=Path(name)
        if path.is_absolute() or '..' in path.parts or digest(folder/path)!=expected:
            raise ValueError(f'Invalid manifest member: {folder}/{path}')
    output=json.loads((folder/'results.json').read_text())
    contexts=('isolated','shared') if domain=='jaxnav' else ('forecast_day','open_season')
    if set(output)!=set(contexts):raise ValueError('Missing or extra context')
    out_counts=Counter()
    jax_bank=np.load(folder/'physical_probes.npz',allow_pickle=False) if domain=='jaxnav' else None
    try:
        for context in contexts:
            unit=output[context]
            bank=jax_bank if domain=='jaxnav' else np.load(folder/f'{context}_banks.npz',allow_pickle=False)
            if set(unit['views'])!={'full','restricted'}:raise ValueError('Missing access condition')
            if domain=='jaxnav':
                oracle=json.loads((folder/'jaxnav_raw'/f'{context}_2'/f'seed_{seed}'/'values.json').read_text())
                reference=np.asarray(oracle['values'])
                if not np.allclose(reference,unit['reference'],atol=0,rtol=0):raise ValueError('Reference mismatch')
                costs=np.asarray(swap_paths(oracle['states'])['costs'])
                if unit['physical_observation_rollouts']!=72 or unit['physical_reference_rollouts']!=20:raise ValueError('Incorrect JaxNav physical count')
            else:
                reference=bank['reference']
                if reference.shape!=(36,64) or not np.allclose(reference.mean(axis=1),unit['reference_means'],atol=1e-14):raise ValueError('Reference bank mismatch')
                if np.any((reference < -1e-7)|(reference > 1+1e-7)):raise ValueError('Reference outside support')
                if set(bank['observation_seeds'].tolist()) & set(bank['reference_seeds'].tolist()):raise ValueError('Reference/observation key overlap')
                expected_seeds=partition_seeds(seed,context,{'calibration':1,'observations':6,'reference':64})
                if (bank['observation_seeds'].tolist()!=expected_seeds['observations'] or
                    bank['reference_seeds'].tolist()!=expected_seeds['reference']):
                    raise ValueError('Seeds differ from the frozen domain-separation rule')
                expected_reference_radius=float(np.sqrt(np.log(2*36/seal['delta'])/(2*64)))
                if not np.isclose(unit['reference_radius'],expected_reference_radius,rtol=0,atol=1e-14):
                    raise ValueError('Reference confidence radius mismatch')
                if unit['physical_observation_episodes']!=288 or unit['physical_reference_episodes']!=2304:raise ValueError('Incorrect BRASIER physical count')
            for access,plans in unit['views'].items():
                if set(plans)!=set(METHODS):raise ValueError('Missing experimental design')
                frozen=seal['plans'][f'{domain}/{context}/{access}']
                for name,row in plans.items():
                    counts=np.asarray(row['counts']); expected=np.asarray(frozen['plan'][name]); ids=np.flatnonzero(counts)
                    if (not np.array_equal(counts,expected) or counts.sum()!=row['budget']
                        or row['budget']!=(12 if domain=='jaxnav' else 48)
                        or row['experiments']!=ids.tolist() or not set(ids)<=set(frozen['accessible'])):
                        raise ValueError('Plan counts/access/budget mismatch')
                    prefix=(f'{context}__{access}__{name}' if domain=='jaxnav' else f'{access}__{name}')
                    recorded_ids=bank[prefix+'__indices']; values=bank[prefix+'__returns']
                    if domain=='jaxnav':
                        if not np.array_equal(np.bincount(recorded_ids,minlength=len(counts)),counts):raise ValueError('Physical JaxNav repeats differ from plan')
                        if not np.allclose(values,reference[recorded_ids],atol=1e-6,rtol=0):raise ValueError('JaxNav observation/reference mismatch')
                        means=np.array([values[recorded_ids==i].mean() for i in ids])
                    else:
                        if not np.array_equal(recorded_ids,ids) or values.shape!=(len(ids),int(counts[ids[0]])) or not np.all(counts[ids]==values.shape[1]):
                            raise ValueError('Physical BRASIER observations differ from plan')
                        if np.any((values < -1e-7)|(values > 1+1e-7)):raise ValueError('Observation outside support')
                        means=values.mean(axis=1)
                    if not np.allclose(means,row['means'],atol=1e-12,rtol=0):raise ValueError('Mean differs from raw physical episodes')
                    radii=np.zeros(len(ids)) if domain=='jaxnav' else np.sqrt(np.log(2*len(frozen['accessible'])/seal['delta'])/(2*counts[ids]))
                    if not np.allclose(radii,row['radii'],atol=1e-12,rtol=0):raise ValueError('Observation confidence radius mismatch')
                    selection=row['selection']
                    if selection['authorized']:raise ValueError('Physical deployment incorrectly authorized')
                    for method in ('conditioned','affine','best_observed','best_observed_mean','point_estimate','status_quo'):
                        if selection[method] not in frozen['targets']:raise ValueError('Selection outside reachable targets')
                        if domain=='jaxnav':
                            target=selection[method]; net=reference-costs
                            gain=net[target]-reference[frozen['baseline']]
                            regret=max(net[frozen['targets']])-net[target]
                            score=row['scores'][method]
                            if not np.allclose([gain,regret],[score['gain_reference_point'],score['regret_reference_point']],atol=1e-10,rtol=0):
                                raise ValueError('JaxNav gain/regret differs from independent recomputation')
                    if domain=='brasier' and selection['conditioned']!=frozen['baseline']:
                        raise ValueError('Unexpected BRASIER conservative non-abstention contradicts constant-model argument')
                    out_counts[(domain,context,access,name)]+=1
            if domain=='brasier':bank.close()
    finally:
        if jax_bank is not None:jax_bank.close()
    return out_counts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seal',required=True,type=Path);p.add_argument('--units',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    if args.output.exists():raise ValueError('Refusing to overwrite audit')
    control=json.loads(args.seal.read_text()); protocol=ROOT/control['protocol']; seal=json.loads(protocol.read_text())
    if digest(protocol)!=control['protocol_sha256']:raise ValueError('Protocol hash differs')
    expected={(d,s) for d,ss in control['assessment_seeds_by_domain'].items() for s in ss}
    seen={}; counts=Counter()
    for status_file in args.units.rglob('status.json'):
        status=json.loads(status_file.read_text());key=(status.get('domain'),status.get('seed'))
        if key not in expected:continue
        if key in seen:raise ValueError('Duplicate final unit: '+str(key))
        seen[key]=str(status_file.parent)
        counts.update(audit_unit(status_file.parent,seal,digest(args.seal),*key))
    missing=expected-set(seen)
    if missing:raise ValueError('Missing final units: '+str(sorted(missing)))
    for domain,contexts in [('jaxnav',('isolated','shared')),('brasier',('forecast_day','open_season'))]:
        for ctx in contexts:
            for access in ('full','restricted'):
                for name in METHODS:
                    if counts[(domain,ctx,access,name)]!=len(control['assessment_seeds_by_domain'][domain]):
                        raise ValueError('Missing view: '+str((domain,ctx,access,name)))
    report={'seal_sha256':digest(args.seal),'unit_count':len(seen),'view_counts':{'/'.join(k):v for k,v in sorted(counts.items())},
            'checks':['identity, complete groups, artifact SHA-256, source checks, plan budgets and access',
                      'physical episode counts and raw observations match recorded means',
                      'reference bank values, independent BRASIER keys and support',
                      'all conservative BRASIER proposals remain status quo'],
            'limitations':['does not establish H3 or H4','does not establish simulator reproducibility',
                           'does not independently verify every numerical LP or BRASIER deployment cost'],
            'status':'passed'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':'passed','unit_count':len(seen),'report':str(args.output)}))

if __name__=='__main__':main()

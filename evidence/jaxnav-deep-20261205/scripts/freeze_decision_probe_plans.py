#!/usr/bin/env python3
"""Freeze pilot-trained fixed designs before new resource or final observations."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import secrets

import numpy as np
from cora.reconfiguration.decision_design import plans_from_pilot

ROOT=Path(__file__).resolve().parents[1]
PILOT=ROOT/'outputs/prospective_grid5000/cora-prospective-pilot64-20261205-a/remote/output'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def all_ints(o):
    if type(o) is int:
        yield o
    elif isinstance(o,dict):
        for v in o.values(): yield from all_ints(v)
    elif isinstance(o,list):
        for v in o: yield from all_ints(v)


def new_seeds(n):
    forbidden=set()
    for p in (ROOT/'configs').glob('**/*.json'):
        forbidden.update(all_ints(json.loads(p.read_text())))
    for p in (ROOT/'outputs').glob('**/scene.json'):
        try: forbidden.add(json.loads(p.read_text())['scene_seed'])
        except (ValueError, KeyError): pass
    chosen=[]
    while len(chosen)<n:
        candidate=secrets.randbelow(2**31-1)+1
        if candidate not in forbidden:
            forbidden.add(candidate); chosen.append(candidate)
    return chosen


def make_plan(domain,context,access,manifest):
    paths=[PILOT/domain/context/str(s)/access/'scene.json' for s in (985011,985012)]
    rows=[]; pilot_costs=[]; digests={}; first=None
    for p in paths:
        if manifest['artifacts_sha256'].get(str(p.relative_to(PILOT)))!=digest(p):
            raise ValueError('Pilot scene checksum mismatch: '+str(p))
        scene=json.loads(p.read_text()); a=scene['accessible']
        if first is None: first=scene
        for key in ('features','accessible','targets','baseline'):
            if scene[key] != first[key]: raise ValueError('Pilot catalogue/design mismatch: '+key)
        if domain=='jaxnav':
            # Exhaustively recorded deterministic pilot, but only accessible
            # observations are exposed to training; evaluation remains disjoint.
            row=np.asarray(scene['reference_means'])[a]
        else:
            raw_path=p.with_name('raw_banks.npz')
            if manifest['artifacts_sha256'].get(str(raw_path.relative_to(PILOT)))!=digest(raw_path):
                raise ValueError('Pilot bank checksum mismatch: '+str(raw_path))
            with np.load(raw_path,allow_pickle=False) as raw:
                indices=raw['calibration_indices'].tolist()
                values=raw['calibration_normalized_return']
                row=np.asarray([values[indices.index(i)].mean() for i in a])
            digests[str(raw_path.relative_to(ROOT))]=digest(raw_path)
        rows.append(row.tolist()); pilot_costs.append([float('inf') if v is None else v for v in scene['costs']]);digests[str(p.relative_to(ROOT))]=digest(p)
    costs=np.mean(np.asarray(pilot_costs),axis=0).tolist()
    result=plans_from_pilot(first['features'],first['accessible'],first['targets'],costs,first['baseline'],rows,
                            budget=12 if domain=='jaxnav' else 48,rank_probes=8,wide_probes=12,
                            deterministic=domain=='jaxnav', probe_batch=1 if domain=='jaxnav' else 4, unique_decision=True)
    return {'domain':domain,'context':context,'access':access, 'states':first['states'],
            'features':first['features'],'accessible':first['accessible'],'targets':first['targets'],
            'baseline':first['baseline'],'pilot_mean_costs':[None if not np.isfinite(v) else v for v in costs],
            'cost_note':'Mean normalized pilot cost used for fixed design; each evaluation scene supplies its own common deployment costs to all methods',
            'eta':first['structural_bound'], 'pilot_scene_seeds':[985011,985012],
            'pilot_inputs':digests,'plan':result}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    if args.output.exists(): raise ValueError('Refusing to overwrite an existing frozen protocol')
    manifest=json.loads((PILOT/'manifest.json').read_text())
    if manifest.get('status')!='complete': raise ValueError('Completed development pilot required')
    plans={}
    for domain,contexts in [('jaxnav',('isolated','shared')),('brasier',('forecast_day','open_season'))]:
        for context in contexts:
            for access in ('full','restricted'):
                key='/'.join((domain,context,access))
                plans[key]=make_plan(domain,context,access,manifest)
    # Separate, distinct seeds are generated only after all plans were selected.
    seeds=new_seeds(10)
    o={'format':'cora-decision-design-freeze-v2',
       'stage':'pre-assessment frozen plans; resource pilot before final evaluation',
       'frozen_utc':datetime.now(timezone.utc).isoformat(),
       'pilot_seeds':seeds[:2], 'candidate_final_seeds':seeds[2:],
       'seed_rule':'cryptographically generated after plans, absent from known historical configs and archived scene identities; pilot and final disjoint',
       'budget_note':'JaxNav 12 deterministic rollout queries per method (rank plan counts repeated rollouts, no extra information); BRASIER 48 organization-episodes per method. Data generated for union of plans and independent references separately charged.',
       'final_count_rule':'decide number of candidate final scenes using pilot runtime, memory and storage only; no selection on outcomes; preserve all results and failures',
       'measurement':'same per-organization episode keys across designs, use declared prefix counts; selectors receive only their own observations; exhaustive references use different keys',
       'delta':.05,'brasier_observation_support':[0.,1.], 'brasier_reference_repetitions':64,
       'horizon':120, 'jaxnav_gamma':.99,'brasier_gamma':1.,
       'plans':plans,'development_pilot_manifest_sha256':digest(PILOT/'manifest.json'),
       'sources':{str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__), ROOT/'src/cora/reconfiguration/decision_design.py',ROOT/'src/cora/reconfiguration/identified_set.py',ROOT/'src/cora/reconfiguration/box_reconstruction.py']},
       'limitations':['only two pilot scenes per context, fragile priorities','H3 is assumed on new scenes; no operational certificate', 'finite BRASIER reference, uncertainty must be reported', 'final organizations installed atomically; transitions not executed']}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'protocol':str(args.output),'sha256':digest(args.output),'pilot_seeds':seeds[:2],
                      'candidate_final_count':8,'plans':{k:v['plan']['decision'] for k,v in plans.items()}},indent=2))

if __name__=='__main__':main()

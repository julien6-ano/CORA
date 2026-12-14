#!/usr/bin/env python3
"""Freeze independently seeded calibration, then calibration-derived final JaxNav design."""
from __future__ import annotations
import argparse, copy, hashlib, json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from cora.reconfiguration.marginal_h3 import minimax_residual_bounds, calibrate_scene_scores
from freeze_decision_probe_plans import new_seeds
from run_decision_probe_campaign import source_hashes, ROOT, digest


def save(path, data):
    if path.exists(): raise ValueError(f'Cannot overwrite {path}')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def freeze_base(seed_file):
    base=ROOT/'configs/decision_probe_plans_v2.json'
    protocol=json.loads(base.read_text())
    seeds=json.loads(seed_file.read_text()) if seed_file else new_seeds(280)
    if len(seeds)!=280 or len(set(seeds))!=280 or any(type(s) is not int or s<1 for s in seeds):raise ValueError("Invalid fixed seed list")
    if seed_file:
        from freeze_decision_probe_plans import all_ints
        for registry in (ROOT/'configs').glob('brasier*seed*.json'):
            if set(seeds) & set(all_ints(json.loads(registry.read_text()))):
                raise ValueError(f'Fixed seeds overlap reserved BRASIER registry: {registry}')
    manifest={'format':'cora-jaxnav-deep-precalibration-v1','created_utc':datetime.now(timezone.utc).isoformat(),
      'calibration_seeds':seeds[:80],'final_seeds':seeds[80:],
      'source_protocol_sha256':digest(base),'protocol':'configs/jaxnav_deep_calibration_protocol.json',
      'alpha_conformal':0.04,'n_calibration_per_context':80,'n_final_per_context':200,
      'primary_family_size':8,'primary_family':'two domains × two contexts × two contrasts, including any infeasible BRASIER cells',
      'primary_access':'restricted','primary_design':'decision','primary_comparisons':['conditioned - best_observed','conditioned - point_estimate'],
      'hypotheses':'H3 marginal only under exchangeable scenes, H4 deterministic given scene and key; numerical LP tolerance applies',
      'training_plans':'pre-existing frozen decision_probe_plans_v2',
      'reference_use':'calibration catalogues and final private exhaustive references separately; final selectors see only own observations',
      'source_hashes':source_hashes()}
    path=ROOT/manifest['protocol'];save(path,protocol)
    manifest['protocol_sha256']=digest(path)
    save(ROOT/'configs/jaxnav_deep_precalibration.json',manifest)
    seal={'protocol':manifest['protocol'],'protocol_sha256':manifest['protocol_sha256'],'source_hashes':manifest['source_hashes'],
          'assessment_seeds':manifest['calibration_seeds'],'assessment_seeds_by_domain':{'jaxnav':manifest['calibration_seeds']},
          'analysis_sha256':digest(ROOT/'scripts/report_decision_probe_campaign.py'),
          'freezer_sha256':digest(ROOT/'scripts/freeze_decision_probe_assessment.py')}
    save(ROOT/'configs/jaxnav_deep_calibration_seal.json',seal)
    print('Calibration and final identities frozen:',len(seeds))


def freeze_final(units):
    manifest=json.loads((ROOT/'configs/jaxnav_deep_precalibration.json').read_text())
    protocol=json.loads((ROOT/manifest['protocol']).read_text())
    if digest(ROOT/manifest['protocol'])!=manifest['protocol_sha256'] or source_hashes()!=manifest['source_hashes']:
        raise ValueError('Frozen calibration source or protocol changed')
    paths=list(units.rglob('status.json')); expected=set(manifest['calibration_seeds']);found={}
    for p in paths:
        s=json.loads(p.read_text()); seed=s.get('seed')
        if seed not in expected or seed in found or s.get('status')!='complete' or s.get('domain')!='jaxnav':raise ValueError('Unexpected, duplicate or incomplete calibration unit')
        if s.get('seal_sha256') != digest(ROOT/'configs/jaxnav_deep_calibration_seal.json'):raise ValueError('Calibration seal mismatch')
        m=json.loads((p.parent/'manifest.json').read_text())
        for name,h in m['files'].items():
            target=(p.parent/name).resolve()
            if not target.is_relative_to(p.parent.resolve()) or digest(target)!=h:raise ValueError('Calibration artifact integrity mismatch')
        found[seed]=p.parent
    if set(found)!=expected:raise ValueError(f'Calibration incomplete: {len(found)}/{len(expected)}')
    bounds={}
    for context in ('isolated','shared'):
        x=np.asarray(protocol['plans'][f'jaxnav/{context}/full']['features'],float)
        scores=[]
        for seed in manifest['calibration_seeds']:
            record=json.loads((found[seed]/'results.json').read_text())
            y=np.asarray(record[context]['reference'],float)
            scores.append(minimax_residual_bounds(x,y,np.zeros(len(y)))['upper'])
        cal=calibrate_scene_scores([str(s) for s in manifest['calibration_seeds']],scores,manifest['alpha_conformal'])
        bounds[context]={'threshold':cal.threshold,'rank':cal.rank,'n':cal.n,'scores_upper':scores}
        for access in ('full','restricted'):protocol['plans'][f'jaxnav/{context}/{access}']['eta']=cal.threshold
    final_protocol=ROOT/'configs/jaxnav_deep_final_protocol.json';save(final_protocol,protocol)
    seal={'protocol':str(final_protocol.relative_to(ROOT)),'protocol_sha256':digest(final_protocol),'source_hashes':manifest['source_hashes'],
          'assessment_seeds':manifest['final_seeds'],'assessment_seeds_by_domain':{'jaxnav':manifest['final_seeds']},
          'calibration_seal_sha256':digest(ROOT/'configs/jaxnav_deep_calibration_seal.json'),
          'precalibration_sha256':digest(ROOT/'configs/jaxnav_deep_precalibration.json'),
          'calibration_bounds':bounds,'primary_family_size':8,
          'analysis_sha256':digest(ROOT/'scripts/report_decision_probe_campaign.py'),
          'freezer_sha256':digest(ROOT/'scripts/freeze_decision_probe_assessment.py')}
    save(ROOT/'configs/jaxnav_deep_final_seal.json',seal)
    print(json.dumps({c:{k:v for k,v in x.items() if k!='scores_upper'} for c,x in bounds.items()},indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','calibrate']);p.add_argument('--units',type=Path);p.add_argument('--seed-file',type=Path);a=p.parse_args()
 if a.action=='prepare':freeze_base(a.seed_file)
 elif a.units:freeze_final(a.units)
 else:p.error('calibrate requires --units')

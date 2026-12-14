#!/usr/bin/env python3
"""Freeze independent assessment seeds and exact sources from resource evidence.

Does not open scientific results, merely status, duration, maximum RSS, storage
and input hashes from the dedicated pilot. Refuses an inadequate budget instead
of silently shrinking the requested 86 scenes. Failures are never filtered by
scientific outcome.
"""
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path

from run_decision_probe_campaign import source_hashes, digest, ROOT
from freeze_decision_probe_plans import new_seeds


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--resource-seal',type=Path,required=True)
    p.add_argument('--jaxnav-pilot',type=Path,required=True)
    p.add_argument('--brasier-pilot',type=Path,required=True)
    p.add_argument('--available-core-hours',type=float,required=True)
    p.add_argument('--available-storage-gib',type=float,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reuse-assessment-seal',type=Path)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Refusing to overwrite an existing final seal')
    seal=json.loads(a.resource_seal.read_text())
    protocol=ROOT/seal['protocol']
    cfg=json.loads(protocol.read_text())
    if digest(protocol)!=seal['protocol_sha256'] or source_hashes()!=seal['source_hashes']:
        raise ValueError('Sources or plans differ from the measured resource pilot')
    pilots=[]
    for domain,path in [('jaxnav',a.jaxnav_pilot),('brasier',a.brasier_pilot)]:
        status=json.loads((path/'status.json').read_text())
        if (status['stage']!='resource_pilot' or status['domain']!=domain or status['status']!='complete'
            or status.get('source_integrity_after_execution')!='verified'
            or status['seal_sha256']!=digest(a.resource_seal)):
            raise ValueError('Completed and source-verified pilot required for '+domain)
        manifest=json.loads((path/'manifest.json').read_text())
        for name,expected in manifest['files'].items():
            if digest(path/name)!=expected: raise ValueError('Pilot output digest mismatch')
        nbytes=sum(f.stat().st_size for f in path.rglob('*') if f.is_file())
        pilots.append({'domain':domain,'path':str(path),'status_sha256':digest(path/'status.json'),
                       'manifest_sha256':digest(path/'manifest.json'),'wall_seconds':status['wall_seconds'],
                       'max_rss_kib':max(status['max_rss_kib'],status.get('max_child_rss_kib',0)),
                       'bytes':nbytes})
    n=86; nb=16; safety=1.5; cores=4
    predicted_hours=cores*sum((n if r['domain']=='jaxnav' else nb)*r['wall_seconds'] for r in pilots)/3600*safety
    predicted_gib=sum((n if r['domain']=='jaxnav' else nb)*r['bytes'] for r in pilots)/(1024**3)*safety
    if predicted_hours>a.available_core_hours or predicted_gib>a.available_storage_gib:
        raise ValueError('Estimated 86-scene resource use exceeds the stated capacity')
    # First eight were declared before the resource pilot; the remaining seeds
    # are drawn after selection but before any assessment observations.
    candidates=cfg['candidate_final_seeds']
    if a.reuse_assessment_seal:
        previous=json.loads(a.reuse_assessment_seal.read_text())
        if previous['protocol_sha256'] != seal['protocol_sha256'] or previous['resource_seal_sha256'] != digest(a.resource_seal):
            raise ValueError('Previous assessment seed list has different provenance')
        seeds=previous['assessment_seeds']
        if seeds[:len(candidates)]!=candidates:raise ValueError('Previously drawn candidate seeds differ')
    else:
        additional=new_seeds(n-len(candidates))
        seeds=candidates+additional
    if len(set(seeds))!=n or set(seeds)&set(cfg['pilot_seeds']):
        raise ValueError('Seed collision')
    result={'format':'cora-decision-execution-seal-v1','stage':'final independent assessment, not yet generated',
       'created_utc':datetime.now(timezone.utc).isoformat(),'protocol':seal['protocol'],
       'protocol_sha256':seal['protocol_sha256'],'source_hashes':seal['source_hashes'],
       'resource_seal_sha256':digest(a.resource_seal),'resource_pilots':pilots,
       'assessment_seeds':seeds,'assessment_seeds_by_domain':{'jaxnav':seeds,'brasier':seeds[:nb]},
       'assessment_scene_count_per_domain_context':{'jaxnav':n,'brasier':nb},
       'brasier_count_rationale':'Independent prefix; C1/interval-width diagnostics only. Every conservative C3 decision is mathematically status quo because all observation boxes include 0.5.',
       'sizing':{'basis':'wall time and bytes only; no pilot scientific outcome', 'cores_per_job':cores,'safety_factor':safety,
           'estimated_core_hours':predicted_hours,'estimated_storage_gib':predicted_gib,
           'available_core_hours_reported':a.available_core_hours,'available_storage_gib_reported':a.available_storage_gib,
           'statistical_power':'not established; small resource pilot cannot establish power'},
       'primary_analysis':{'family':'four JaxNav groups context × access; no primary C3 analysis in BRASIER',
           'contrast':'conditioned selector regret, decision-oriented plan minus rank-repeat plan, matched on scene',
           'ci':'paired scene bootstrap 95% nominal and Bonferroni-adjusted across four groups',
           'random_seed':27910324,'resamples':10000,'no_equivalence_conclusion_from_nonsignificance':True},
       'candidate_seed_generation':'8 previously drawn candidates followed by 78 newly random seeds absent from known configurations and scene identities; BRASIER uses fixed first 16',
       'superseded_seal_sha256':digest(a.reuse_assessment_seal) if a.reuse_assessment_seal else None,
       'freezer_sha256':digest(Path(__file__)),
       'analysis_sha256':digest(ROOT/'scripts/report_decision_probe_campaign.py')}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'seal':str(a.output),'sha256':digest(a.output),'jaxnav_scenes':n,'brasier_scenes':nb,
                      'estimated_core_hours':predicted_hours,'estimated_storage_gib':predicted_gib}))

if __name__=='__main__':main()

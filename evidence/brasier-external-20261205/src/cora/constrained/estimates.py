"""Outcome-free accounting and separately measured pilot footprints."""
from pathlib import Path
import math
from .protocols import catalogue,expected_results,profile_id


def estimate(config):
    rows=[]
    for p in config['profiles']:
        if p['protocol']=='physical':
            from .native import commitment_constraints
            k=commitment_constraints(p['blocks']).count()
        else:k=catalogue(p['blocks'],p.get('topology','chain' if p['protocol']=='implicit' else 'rectangular')).count()
        count=len(p['seeds'])*len(p['methods'])*len(p['budgets'])
        q=len(p['seeds'])*sum(p['budgets'])*sum(m!='no_op' for m in p['methods'])
        refs=k*len(p['seeds']) if p['protocol']=='physical' else 0
        rows.append({'profile':profile_id(p),'procedures':count,'organizations':k,'logical_query_ceiling':q,
                     'reference_episode_count':refs,'physical_episode_ceiling':refs+q if refs else 0,
                     'base_dimensions':1+5*p['blocks'],'max_pair_dimensions':1+5*p['blocks']+50})
    episodes=sum(p['physical_episode_ceiling'] for p in rows);queries=sum(p['logical_query_ceiling'] for p in rows)
    return {'profiles':rows,'procedures':len(expected_results(config)),
            'logical_query_ceiling':sum(p['logical_query_ceiling'] for p in rows),
            'physical_episode_ceiling':sum(p['physical_episode_ceiling'] for p in rows),
            'file_ceiling':episodes*(32+2*math.ceil(config['horizon']/config['chunk_steps']))+queries+32*len(expected_results(config)),
            'storage_note':'Measure per context on the server; preserve all unique traces and account for raw plus portable export. No automatic protocol reduction.',
            'core_hour_cap':512,'performance_claimed':False}


def pilot_measurement(root):
    from cora.server.storage import read_json,atomic_json
    root=Path(root);manifest=read_json(root/'run_manifest.json');native=[]
    for p in root.glob('**/episode.json'):
        if 'export' in p.relative_to(root).parts or 'sources' in p.relative_to(root).parts:continue
        if (p.parent/'COMPLETED.json').exists():native.append(sum(f.stat().st_size for f in p.parent.rglob('*') if f.is_file()))
    events=list(root.glob('**/model_events/*.npz'));events=[p for p in events if 'export' not in p.relative_to(root).parts]
    atomic_json(root/'pilot_measurement.json',{'pilot_only':True,'executed_episodes':len(native),
        'target_protocol_resource_counts':estimate(manifest['config'].get('pilot_target_config',manifest['config'])),
        'max_episode_bytes':max(native,default=0),'mean_episode_bytes':sum(native)/len(native) if native else 0,
        'max_model_event_bytes':max((p.stat().st_size for p in events),default=0),
        'all_run_bytes_excluding_export':sum(p.stat().st_size for p in root.rglob('*') if p.is_file() and 'export' not in p.relative_to(root).parts),
        'note':'Engineering measurements only. Per-context planning is required; no new hypothesis evidence.'})

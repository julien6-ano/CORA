"""Protocol resource accounting; no environment reset, rollout or fitting."""
from collections import defaultdict
from pathlib import Path
from cora.server.protocols import profile_id


def estimate(config):
    profiles=[]
    for p in config['profiles']:
        native=p['protocol']!='composition';k=36 if native else 6**p['blocks']
        procedures=len(p['seeds'])*len(p['methods'])*len(p['budgets'])
        queries=len(p['seeds'])*sum(b for b in p['budgets'])*sum(m!='no_op' for m in p['methods'])
        refs=len(p['seeds'])*k*config['reference_repetitions'] if native else 0
        # All configured native controllers are deterministic; caches are private
        # to each standalone method/budget procedure. This is an upper bound.
        episodes=1+refs+len(p['seeds'])*sum(min(k,b) for b in p['budgets'])*sum(m!='no_op' for m in p['methods']) if native else 0
        dimension=k if native else 1+5*p['blocks']
        profiles.append({'profile':profile_id(p),'procedures':procedures,'logical_query_ceiling':queries,
                         'reference_episode_count':refs,'physical_episode_ceiling':episodes,
                         'contrast_matrix_lower_estimate_bytes':k*k*dimension*8,
                         'note':'Exact CORA/RAGE contrast computations scale quadratically in target count; additional workspaces and native JIT memory are not included.'})
    return {'profiles':profiles,'procedures':sum(p['procedures'] for p in profiles),
            'logical_query_ceiling':sum(p['logical_query_ceiling'] for p in profiles),
            'physical_episode_ceiling':sum(p['physical_episode_ceiling'] for p in profiles),
            'storage_estimate':'Run the separate pilot to measure bytes per episode and elapsed times; no protocol is automatically reduced.'}


def pilot_measurement(root):
    from cora.server.storage import atomic_json, read_json
    root=Path(root);episodes=list(root.glob('**/episode.json'))
    sizes=[]
    for p in episodes:
        sizes.append(sum(f.stat().st_size for f in p.parent.rglob('*') if f.is_file()))
    models=list(root.glob('units/**/model_events/*.npz'))
    model_sizes=[p.stat().st_size for p in models]
    config=read_json(root/'run_manifest.json')['config']
    target=config.get('pilot_target_config')
    record={'pilot_only':True,'model_events':len(model_sizes),'model_event_bytes':sum(model_sizes),
            'max_model_event_bytes':max(model_sizes,default=0),
            'all_run_files_excluding_export':sum(1 for p in root.rglob('*') if p.is_file() and 'export' not in p.relative_to(root).parts),
            'all_run_bytes_excluding_export':sum(p.stat().st_size for p in root.rglob('*') if p.is_file() and 'export' not in p.relative_to(root).parts),
            'target_protocol_resource_counts':estimate(target) if target else None,
            'executed_episodes':len(sizes),'total_recorded_episode_bytes':sum(sizes),
            'max_episode_bytes':max(sizes,default=0),'mean_episode_bytes':sum(sizes)/len(sizes) if sizes else 0,
            'note':'Pilot only, not hypothesis evidence. Extrapolate per context; file count, compilation and O(K^2) design costs also matter.'}
    atomic_json(root/'pilot_measurement.json',record)
    return record

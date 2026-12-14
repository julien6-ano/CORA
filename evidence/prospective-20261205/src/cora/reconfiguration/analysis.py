"""Trace-only analysis, reference uncertainty, paired contrasts and replays.

Never imports simulation, a controller, or BRASIER. Can rebuild imported data
on a workstation without the physical environment packages being available.
"""
from pathlib import Path
import json
import math
import numpy as np
from cora.server.storage import read_json,atomic_json,inventory,digest
from .protocols import resource_counts,result_path


def pilot_measurement(root):
    root=Path(root);m=read_json(root/'run_manifest.json');c=m['config'];target=c.get('pilot_target_config',c)
    completed=list(root.glob('observations/**/episode/COMPLETED.json'))
    sizes=[sum(p.stat().st_size for p in f.parent.rglob('*') if p.is_file()) for f in completed]
    # Session wall time, installation excluded here and charged separately by
    # the OAR allocation ledger; no benchmark-speed claim is inferred.
    resources=[json.loads(line) for line in (root/'resources.jsonl').read_text().splitlines()] if (root/'resources.jsonl').exists() else []
    elapsed=max((r['elapsed_seconds'] for r in resources),default=0.)
    counts=resource_counts(target);pilot_counts=resource_counts(c)
    horizon_ratio=max(target['horizon'][d]/c['horizon'][d] for d in target['horizon'])
    multiplier=counts['physical_episode_ceiling']/max(1,pilot_counts['physical_episode_ceiling'])*horizon_ratio
    estimate=elapsed*8/3600*multiplier
    def memory_bytes(value):
        if not value:return 0
        fields=value.split();return int(fields[0])*(1024 if len(fields)>1 and fields[1]=='kB' else 1)
    peak_worker=max((memory_bytes(p.get('status',{}).get('VmHWM')) for r in resources for p in r.get('processes',[])),default=0)
    peak_sum=max((sum(memory_bytes(p.get('status',{}).get('VmRSS')) for p in r.get('processes',[])) for r in resources),default=0)
    power={str(b):float(2*np.sqrt(np.log(4/target['delta'])/(2*((b//2)//2)))) for b in sorted({b for p in target['profiles'] for b in p['budgets']})}
    out={'role':'resource pilot; linear planning projection, not a measured full-campaign runtime',
        'target_protocol_resource_counts':counts,'max_episode_bytes':int(max(sizes,default=0)*horizon_ratio),
        'max_model_event_bytes':max((p.stat().st_size for p in root.rglob('result.json')),default=0),
        'measured_native_episodes':len(completed),'measured_wall_seconds':elapsed,'max_observed_worker_hwm_bytes':peak_worker or None,'max_observed_sum_worker_rss_bytes':peak_sum or None,
        'confirmation_minimum_positive_mean_net_gain_normalized':{'physical_bounded_returns':power,'known_analytic_generator':{b:v*.1 for b,v in power.items()}},
        'projected_final_core_hours':estimate,'within_final_core_hour_cap':bool(elapsed>0 and estimate<=384),
        'projection_caveats':['different episode horizons and instances','compile/setup and I/O may not scale linearly','check peak RAM and remaining shared ledger before launch'],
        'raw_plus_export_bytes_with_margin':int(3*(max(sizes,default=0)*horizon_ratio*counts['physical_episode_ceiling']))}
    atomic_json(root/'pilot_measurement.json',out);return out


def analyze(root,render=False):
    root=Path(root);m=read_json(root/'run_manifest.json');coverage=inventory(root);c=m['config']
    specification={result_path(p,s,method,b):(p,s,method,b) for p in c['profiles'] for s in p['seeds'] for method in p['methods'] for b in p['budgets']}
    rows=[]
    for name in coverage['results']:
        row=read_json(root/name);p,seed,method,budget=specification[name]
        if (row['case'],row['controller'],row['seed'],row['method'],row['budget'])!=(p['case'],p['controller'],seed,method,budget):raise ValueError('Result identity differs from frozen protocol')
        rows.append(row)
    out=root/'analysis';out.mkdir(exist_ok=True)
    rng=np.random.default_rng(c['analysis']['bootstrap_seed']);repetitions=c['analysis']['bootstrap_repetitions']
    summaries=[];contrasts=[]
    for case,controller in sorted({(r['case'],r['controller']) for r in rows}):
        subset=[r for r in rows if (r['case'],r['controller'])==(case,controller)]
        for method,budget in sorted({(r['method'],r['budget']) for r in subset}):
            rs=[r for r in subset if (r['method'],r['budget'])==(method,budget)]
            record={'case':case,'controller':controller,'method':method,'budget':budget,'instance_count':len(rs),'unsupported_records':sum(not r.get('method_supported',True) for r in rs)}
            for metric in ('regret','gain','adopted','queries','harmful_reference_mean','harmful_resolved_by_reference','constraint_satisfied','identifiable_heldout_rmse'):
                vals=[float(r[metric]) for r in rs if r.get(metric) is not None]
                record['mean_'+metric]=float(np.mean(vals)) if vals else None
            record['reference_uncertainty_note']='regret intervals per instance retained; no population-truth or equivalence assertion'
            summaries.append(record)
        for a,b in c['analysis']['contrasts']:
            left={r['seed']:r['regret'] for r in subset if (r['method'],r['budget'])==(a,c['analysis']['primary_budget']) and r.get('method_supported',True)}
            right={r['seed']:r['regret'] for r in subset if (r['method'],r['budget'])==(b,c['analysis']['primary_budget']) and r.get('method_supported',True)}
            seeds=sorted(left.keys()&right.keys());values=np.array([left[s]-right[s] for s in seeds])
            interval=None
            if len(values)>1:
                means=rng.choice(values,(repetitions,len(values))).mean(1);alpha=.05/len(c['analysis']['contrasts'])
                interval=np.quantile(means,[alpha/2,1-alpha/2]).tolist()
            contrasts.append({'case':case,'controller':controller,'left':a,'right':b,'paired_instance_seeds':seeds,
                'difference':float(values.mean()) if len(values) else None,'family_adjusted_seed_bootstrap_interval':interval,
                'reference_uncertainty_not_absorbed_by_bootstrap':True,'partial_pairing':left.keys()!=right.keys(),'unsupported_records_retained_in_summaries':sum(not r.get('method_supported',True) for r in subset if r['method'] in (a,b) and r['budget']==c['analysis']['primary_budget']),
                'interpretation':'difference of finite-reference regret estimates, not exact population regret'})
    atomic_json(out/'statistics.json',{'coverage':coverage,'summaries':summaries,'paired_contrasts':contrasts,
        'assessment_role':c['assessment_role'],'all_results_included':True,'new_simulations_during_analysis':0})
    # Keep analysis provenance separate from immutable server sources/episodes.
    atomic_json(out/'provenance.json',{'analysis_source_sha256':digest(Path(__file__)),'input_result_sha256':{name:digest(root/name) for name in coverage['results']},'simulation_calls':0})
    if render and summaries:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['pdf.fonttype']=42
        for case,controller in sorted({(r['case'],r['controller']) for r in summaries}):
            fig,ax=plt.subplots(figsize=(6,4))
            for method in sorted({r['method'] for r in summaries}):
                points=sorted([r for r in summaries if (r['case'],r['controller'],r['method'])==(case,controller,method)],key=lambda r:r['budget'])
                if points:ax.plot([r['budget'] for r in points],[r['mean_regret'] for r in points],'o-',label=method)
            ax.set(xlabel='Query budget',ylabel='Mean regret against finite reference',title=case+' / '+controller);ax.legend(fontsize=7);fig.tight_layout()
            for ext in ('png','pdf'):fig.savefig(out/(case+'_'+controller+'.'+ext),dpi=160)
            plt.close(fig)
        from .visuals import render_examples
        render_examples(root,rows,out/'replays')
    return out

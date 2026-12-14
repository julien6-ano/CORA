"""Offline reconstruction and paired prospective contrasts. No physics imports."""
from pathlib import Path
from collections import defaultdict
import csv
import html
import io
import json
import platform
import numpy as np
from cora.server.storage import read_json,atomic_json,inventory,digest,identity,seal,verify_unit


def contrasts_plan(config):
    contrasts=[]
    for p in config['profiles']:
        if p['protocol']=='implicit':continue
        methods=p['methods'];active='active' if p['protocol']=='identifiability' else 'active_local'
        controls=['uniform','rage'] if p['protocol']=='identifiability' else ['uniform_local','rage_local','active_fixed','active_saturated','active_quotient_off']
        for control in controls:
            if active in methods and control in methods:
                contrasts.append({'protocol':p['protocol'],'case':p['case'],'controller':p['controller'],
                    'method':active,'control':control,'budget':config['analysis']['primary_budget'][p['protocol']],
                    'metric':'heldout_rmse' if p['protocol']=='identifiability' else 'regret'})
    # Equal-context aggregates are declared before outcomes as additional
    # members of the same simultaneous-comparison family.
    for study,method,control in sorted({(s['protocol'],s['method'],s['control']) for s in contrasts}):
        specs=[s for s in contrasts if (s['protocol'],s['method'],s['control'])==(study,method,control)]
        contrasts.append({**specs[0],'case':'ALL_CONTEXTS','controller':'ALL_CONTROLLERS',
                          'contexts':[[s['case'],s['controller']] for s in specs],
                          'aggregation':'equal context means within paired seed; require every declared context'})
    return contrasts


def statistics(rows,config):
    groups=defaultdict(list)
    for row in rows:groups[(row['protocol'],row['case'],row['controller'],row['method'],row['budget'])].append(row)
    summaries=[];rng=np.random.default_rng(config['analysis']['bootstrap_seed']);reps=config['analysis']['bootstrap_repetitions']
    metrics=('heldout_rmse','identifiable_heldout_rmse','regret','gain','elapsed_seconds','goals_reached','collisions','goals_delta','collisions_delta','queries','identifiable_target_count','target_count')
    for key,items in sorted(groups.items()):
        s=dict(zip(('protocol','case','controller','method','budget'),key));s.update(planned_observed=len(items),unsupported=sum(r['status']!='completed' for r in items))
        for metric in metrics:
            values=[r[metric] for r in items if r['status']=='completed' and r.get(metric) is not None]
            if values:
                ci=None
                if len(values)>1:ci=np.quantile(rng.choice(values,(reps,len(values))).mean(1),[.025,.975]).tolist()
                s[metric]={'n':len(values),'mean':float(np.mean(values)),'median':float(np.median(values)),'descriptive_95ci':ci}
        summaries.append(s)
    plan=contrasts_plan(config);contrasts=[]
    for spec in plan:
        k=(spec['protocol'],spec['case'],spec['controller']);b=spec['budget'];metric=spec['metric']
        contexts=spec.get('contexts',[[spec['case'],spec['controller']]])
        maps=[]
        for method in (spec['method'],spec['control']):
            by_context=[{r['seed']:r[metric] for r in groups.get((spec['protocol'],case,controller,method,b),[])
                         if r['status']=='completed' and r.get(metric) is not None} for case,controller in contexts]
            common=set.intersection(*(set(m) for m in by_context))
            maps.append({seed:float(np.mean([m[seed] for m in by_context])) for seed in common})
        seeds=sorted(set(maps[0])&set(maps[1]));family=sum(s['protocol']==spec['protocol'] for s in plan)
        planned=set.intersection(*(set(p['seeds']) for p in config['profiles']
            if p['protocol']==spec['protocol'] and [p['case'],p['controller']] in contexts))
        if seeds:
            values=np.array([maps[0][s]-maps[1][s] for s in seeds]);ci=None
            if len(seeds)>1:ci=np.quantile(rng.choice(values,(reps,len(seeds))).mean(1),[.025/family,1-.025/family]).tolist()
            contrasts.append({**spec,'seeds':seeds,'n':len(seeds),'family_size':family,'difference':float(values.mean()),
                              'approximate_familywise_95ci':ci,'differences':values.tolist(),
                              'missing_or_unsupported_pairs_retained_in_coverage':len(planned)-len(seeds)})
    return {'summaries':summaries,'contrasts':contrasts,'planned_contrasts':plan,
            'interpretation':'Approximate paired bootstrap. Unsupported outcomes remain in coverage; zero inclusion is not equivalence.'}


def audit_records(root,rows):
    from cora.server.analysis import episode_arrays_chunk
    total=0;complete_episodes=0;partial_episodes=0;common=set()
    for relative,row in rows:
        directory=(root/relative).parent/row['attempt'];path=directory/'measurements.jsonl'
        records=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        if len(records)!=row.get('method_measurements',0):raise ValueError('Measurement count mismatch')
        reference=read_json(root/row['reference_path']/'values.json') if row.get('reference_path') else None
        admissible={tuple(s):v for s,v in zip(reference['states'],reference['values'])} if reference else {}
        decision=row.get('decision',{});source=decision.get('calibration_source')
        overhead=0
        if source:
            folder=root/source;verify_unit(folder);cal=read_json(folder/'calibration.json')
            overhead=cal['charged_queries'];common.add(source)
            lines=[json.loads(l) for l in (folder/cal['attempt']/'measurements.jsonl').read_text().splitlines()]
            if len(lines)!=overhead or any(r['channel']!=412 or r['phase'] not in ('structure','audit') for r in lines):raise ValueError('Invalid shared calibration stream')
            if [r['index'] for r in lines if r['phase']=='structure']!=cal['structure']['sample_indices'] or [r['index'] for r in lines if r['phase']=='audit']!=cal['audit']['indices']:raise ValueError('Calibration design mismatch')
            if any(r['phase']=='structure' for r in lines[next((i for i,r in enumerate(lines) if r['phase']=='audit'),len(lines)):]):raise ValueError('Model selection continued after audit')
        if row['queries']!=len(records)+overhead:raise ValueError('Charged query mismatch')
        for step,r in enumerate(records):
            if r['step']!=step or abs(r['raw_return']+r['telemetry_noise']-r['outcome'])>1e-10:raise ValueError('Measurement association mismatch')
            if r['phase'] in ('structure','audit'):raise ValueError('Structural/audit data leaked into proposal recorder')
            if r['channel']!=513 or tuple(r['local_states']) not in admissible:raise ValueError('Forbidden organization or stream')
            if abs(admissible[tuple(r['local_states'])]-r['raw_return'])>1e-6:raise ValueError('Reference/measurement association mismatch')
            if r['phase']=='discovery' and any(q['phase']=='confirmation' for q in records[:step]):raise ValueError('Discovery after confirmation')
            if r['episode']:
                summary=read_json(directory/r['episode']/'COMPLETED.json')['summary']
                if abs(summary['return']-r['raw_return'])>1e-10 or summary['metadata']['organization_index']!=r['index'] and not r['cached_deterministic_return']:
                    raise ValueError('Episode/outcome association mismatch')
            total+=1
        if row['queries']>row['budget']:raise ValueError('Budget exceeded')
    for p in root.glob('**/episode.json'):
        if 'export' in p.relative_to(root).parts or 'sources' in p.relative_to(root).parts:continue
        folder=p.parent
        if not (folder/'COMPLETED.json').exists():partial_episodes+=1;continue
        meta=read_json(p);index=read_json(folder/'chunks.json');position=0;value=0.
        for chunk in index['chunks']:
            if chunk['start']!=position:raise ValueError('Noncontiguous episode')
            rewards=episode_arrays_chunk(folder,chunk,"['mean_reward']");value+=float(rewards@meta['gamma']**np.arange(position,position+chunk['steps']));position+=chunk['steps']
        if position!=meta['horizon'] or abs(value-read_json(folder/'COMPLETED.json')['summary']['return'])>1e-8:raise ValueError('Return reconstruction mismatch')
        complete_episodes+=1
    return {'all_checks_passed':True,'method_measurements':total,'shared_calibrations':len(common),'complete_episodes':complete_episodes,'partial_episodes':partial_episodes,'simulation_calls':0}


def analyze(root,render=False):
    from cora.server.storage import ROOT
    root=Path(root);manifest=read_json(root/'run_manifest.json');coverage=inventory(root)
    pairs=[(name,read_json(root/name)) for name in coverage['results']];rows=[r for _,r in pairs]
    deps={str(p.relative_to(ROOT)):digest(p) for p in [*Path(__file__).parent.glob('*.py'),ROOT/'src/cora/server/analysis.py',ROOT/'src/cora/server/storage.py']}
    key=identity({'inputs':{n:digest(root/n) for n,_ in pairs},'source_hashes':deps,'render':render,'python':platform.python_version(),
                  'packages':{n:__import__('importlib.metadata',fromlist=['version']).version(n) for n in ('numpy','matplotlib','Pillow')}})
    local=(root/'import_receipts').exists();destination=root/('local_analyses' if local else 'analyses')/key[:20];destination.mkdir(parents=True,exist_ok=True)
    if (destination/'COMPLETED.json').exists():verify_unit(destination);return destination
    stats=statistics(rows,manifest['config']);audit=audit_records(root,pairs)
    atomic_json(destination/'statistics.json',stats);atomic_json(destination/'audit.json',audit);atomic_json(destination/'coverage.json',coverage)
    atomic_json(destination/'provenance.json',{'execution_fingerprint':manifest['fingerprint'],'analysis_sources':deps,'simulation_calls':0,
                'role':manifest['config'].get('assessment_role'),'server_provenance_mutated':False})
    buffer=io.StringIO();writer=csv.writer(buffer);writer.writerow(['protocol','case','controller','seed','method','budget','status','regret','heldout_rmse','queries'])
    for r in rows:writer.writerow([r.get(k) for k in ('protocol','case','controller','seed','method','budget','status','regret','heldout_rmse','queries')])
    (destination/'results.csv').write_text(buffer.getvalue())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    links=[]
    from .visuals import scientific_figures,matched_panels
    for asset in scientific_figures(root,destination,rows,manifest['config']):links.append(f'<img src="{asset}" width="700">')
    for protocol in ('identifiability','enrichment','physical'):
        selected=[s for s in stats['summaries'] if s['protocol']==protocol]
        if not selected:continue
        cases=sorted({(s['case'],s['controller']) for s in selected});metric='heldout_rmse' if protocol=='identifiability' else 'regret'
        fig,axes=plt.subplots(len(cases),1,figsize=(7,3*len(cases)),squeeze=False)
        for ax,case in zip(axes[:,0],cases):
            entries=[s for s in selected if (s['case'],s['controller'])==case]
            for method in sorted({s['method'] for s in entries}):
                points=sorted((s for s in entries if s['method']==method and metric in s),key=lambda s:s['budget'])
                if points:ax.plot([s['budget'] for s in points],[s[metric]['mean'] for s in points],'o-',label=method)
            ax.set(title='/'.join(case),xlabel='Total query budget',ylabel=metric);ax.legend(fontsize=7)
        fig.tight_layout()
        for extension in ('png','pdf'):fig.savefig(destination/f'{protocol}.{extension}')
        plt.close(fig);links.append(f'<img src="{protocol}.png" width="700">')
    if render:
        from cora.server.analysis import render_episode
        for p in manifest['config']['profiles']:
            if p['protocol']!='physical':continue
            for row in rows:
                if (row['protocol'],row['case'],row['controller'],row['seed'],row['budget'])!=(p['protocol'],p['case'],p['controller'],p['seeds'][0],max(p['budgets'])) or row['status']!='completed':continue
                refroot=root/row['reference_path'];ref=read_json(refroot/'values.json')
                episode=refroot/row['selected_reference_episode'];dest=destination/'media'/p['case']/p['controller']/row['method']
                record=render_episode(episode,dest,f"{p['case']} / {p['controller']} / {row['method']}",row['selected_assignments'],ref['organization_metadata'])
                atomic_json(dest/'source.json',record);links.append(f'<h3>{html.escape(p["case"]+" / "+p["controller"]+" / "+row["method"])}</h3><img src="{dest.relative_to(destination)}/replay.gif" width="650">')
                baseline=destination/'media'/p['case']/p['controller']/'status_quo'
                if not (baseline/'replay.gif').exists():
                    render_episode(refroot/ref['episodes'][0],baseline,f"{p['case']} / {p['controller']} / status quo",ref['assignments'][0],ref['organization_metadata'])
                comparison=dest/'paired';matched_panels(baseline,dest,comparison)
                links.append(f'<img src="{comparison.relative_to(destination)}/comparison.gif" width="1000">')
    label='Independent assessment' if not manifest.get('pilot') else 'Development/resource pilot — not hypothesis evidence'
    (destination/'index.html').write_text(f'<!doctype html><meta charset="utf-8"><h1>{label}</h1><p>Coverage {coverage["completed"]}/{coverage["expected"]}. No favorable outcome assumed.</p>'+''.join(links))
    tex=[r'\section{Recorded constrained assessment}',f'Coverage: {coverage["completed"]}/{coverage["expected"]}. '+label+'.',r'\begin{center}\begin{tabular}{llrr}Study & Method & Budget & Mean\\\hline']
    for s in stats['summaries']:
        metric='heldout_rmse' if s['protocol']=='identifiability' else 'regret'
        if metric in s:tex.append(s['protocol']+' & '+s['method'].replace('_',r'\_')+f" & {s['budget']} & {s[metric]['mean']:.4f}"+r' \\')
    tex.append(r'\end{tabular}\end{center}');(destination/'paper_results.tex').write_text('\n'.join(tex)+'\n')
    seal(destination,{'inputs':len(rows),'simulation_calls':0})
    atomic_json(root/('local_analysis_index.json' if local else 'analysis_index.json'),{'latest':str(destination.relative_to(root)),'rendered':render,'coverage':coverage})
    return destination

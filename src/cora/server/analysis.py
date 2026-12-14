"""Offline-only analysis: reads traces, never imports a simulator or policy."""
from collections import defaultdict
import csv
import hashlib
import html
import io
import json
from pathlib import Path
import platform
import shutil
import subprocess
import numpy as np
from cora.server.storage import atomic_json, digest, identity, inventory, now, read_json


def episode_arrays_chunk(folder, chunk, key):
    if key in chunk['constants']:
        ref=chunk['constants'][key]
        with np.load(folder/ref['file'],allow_pickle=False) as archive:
            value=archive[ref['key']].copy()
        return np.broadcast_to(value,(chunk['steps'],)+value.shape)
    with np.load(folder/chunk['file'],allow_pickle=False) as archive:
        return archive[key].copy()


def episode_arrays(folder, names):
    folder=Path(folder);index=read_json(folder/'chunks.json');result={name:[] for name in names}
    for chunk in index['chunks']:
        with np.load(folder/chunk['file'],allow_pickle=False) as archive:
            for name in names:
                if name in chunk['constants']:
                    reference=chunk['constants'][name]
                    with np.load(folder/reference['file'],allow_pickle=False) as constant:
                        value=constant[reference['key']].copy()
                    result[name].append(np.broadcast_to(value,(chunk['steps'],)+value.shape))
                else:
                    result[name].append(archive[name].copy())
    return {name:np.concatenate(values) for name,values in result.items()}


def audit_measurements(root, rows):
    checked=0;episodes=0
    config=read_json(root/'run_manifest.json')['config']
    for relative,row in rows:
        from cora.server.storage import safe_relative
        if len(safe_relative(row['attempt']).parts)!=1 or not row['attempt'].startswith('attempt-'):
            raise ValueError('Invalid attempt identifier')
        task=(root/relative).parent;directory=task/row['attempt']
        path=directory/'measurements.jsonl';seen=set()
        records=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        if len(records)!=row['queries'] or len(records)>row['budget']:
            raise ValueError('Query count mismatch: '+relative)
        for record in records:
            step=record['step']
            if step in seen or step!=len(seen):
                raise ValueError('Duplicated/out-of-order stream')
            seen.add(step)
            raw=record.get('native_return',record.get('oracle_return'))
            if abs(raw+record['telemetry_noise']-record['outcome'])>1e-12:
                raise ValueError('Measurement association mismatch')
            if record['episode'] is not None:
                folder=directory/record['episode']
                from cora.server.storage import safe_relative
                safe_relative(record['episode'])
                summary=read_json(folder/'COMPLETED.json')['summary']
                if abs(summary['return']-raw)>1e-12 or summary['metadata']['index']!=record['index']:
                    raise ValueError('Episode/measurement association mismatch')
                with np.load(folder/'initial.npz',allow_pickle=False) as initial:
                    assignment=initial['.organization.assignments']
                    if not np.array_equal(assignment,record['assignments']):
                        raise ValueError('Recorded initial organization differs from intervention')
                    if not np.allclose(initial['.env_state.goal'],initial['.mission_goals'][assignment]):
                        raise ValueError('Mission commitment did not set the recorded physical goals')
                if not record['cached_deterministic_return']:
                    episodes+=1
            elif record['index'] not in row['experimental_indices']:
                raise ValueError('Heldout target queried')
            channel=811 if row['protocol']=='composition' else 1 if record['phase']=='discovery' else 2
            expected_noise=float(np.random.default_rng(np.random.SeedSequence([row['seed'],row['budget'],channel,step])).normal(scale=config['telemetry_noise_std']))
            if abs(expected_noise-record['telemetry_noise'])>1e-12:
                raise ValueError('Telemetry stream mismatch')
            checked+=1
    episode_count=0;partial_count=0
    for description in root.glob('**/episode.json'):
        folder=description.parent
        if 'sources' in folder.parts or 'export' in folder.relative_to(root).parts:
            continue
        if not (folder/'COMPLETED.json').exists():
            partial_count+=1;continue
        index=read_json(folder/'chunks.json');meta=read_json(description);next_step=0;value=0.
        for chunk in index['chunks']:
            if chunk['start']!=next_step:
                raise ValueError('Episode chunks are not contiguous')
            rewards=episode_arrays_chunk(folder,chunk,"['mean_reward']")
            if rewards.shape!=(chunk['steps'],):
                raise ValueError('Recorded reward shape mismatch')
            value+=float(rewards @ meta['gamma']**np.arange(next_step,next_step+chunk['steps']))
            next_step+=chunk['steps']
        if next_step!=meta['horizon'] or abs(value-read_json(folder/'COMPLETED.json')['summary']['return'])>1e-8:
            raise ValueError('Recorded discounted return mismatch')
        episode_count+=1
    return {'all_checks_passed':True,'queries_checked':checked,'computed_experiment_episodes':episodes,
            'all_recorded_complete_episodes':episode_count,'partial_episodes_retained':partial_count,
            'scope':'Saved query/outcome/episode association; no physics rerun and no retroactive noise certification.'}


def statistics(rows, config):
    groups=defaultdict(list)
    for _,row in rows:
        groups[(row['protocol'],row['case'],row['controller'],row['method'],row['budget'])].append(row)
    summaries=[]
    descriptive_rng=np.random.default_rng(config['analysis']['bootstrap_seed']+1)
    for key,items in sorted(groups.items()):
        entry=dict(zip(('protocol','case','controller','method','budget'),key));entry['n']=len(items)
        for metric in ('regret','gain','rmse','goals_delta','collisions_delta','net_value','status_quo_value','reference_best_value','goals_reached','collisions','queries','elapsed_seconds'):
            values=[r[metric] for r in items if metric in r]
            if values:
                ci=None
                if len(values)>1:
                    draws=descriptive_rng.choice(values,(config['analysis']['bootstrap_repetitions'],len(values))).mean(1)
                    ci=np.quantile(draws,[.025,.975]).tolist()
                entry[metric]={'mean':float(np.mean(values)),'median':float(np.median(values)),
                               'min':float(min(values)),'max':float(max(values)),
                               'descriptive_95ci':ci}
        entry['adoptions']=sum(r.get('adopted',False) for r in items)
        entry['negative_reference_means']=sum(r.get('harmful_reference_mean',False) for r in items)
        summaries.append(entry)
    contrasts=[]
    planned=config['analysis'].get('primary_contrasts')
    if planned is None:
        from cora.server.protocols import planned_contrasts
        planned=planned_contrasts(config)
    for spec in planned:
        protocol,case,controller,method,budget=(spec[k] for k in ('protocol','case','controller','method','budget'))
        control=spec['control'];metric=spec['metric']
        a={r['seed']:r[metric] for r in groups.get((protocol,case,controller,method,budget),[])}
        b={r['seed']:r[metric] for r in groups.get((protocol,case,controller,control,budget),[])}
        if set(a)!=set(b) or not a:continue
        contrasts.append({**spec,'seeds':sorted(a),'differences':[a[s]-b[s] for s in sorted(a)]})
    rng=np.random.default_rng(config['analysis']['bootstrap_seed'])
    for contrast in contrasts:
        family=sum(c['protocol']==contrast['protocol'] for c in planned)
        values=np.array(contrast['differences']);n=len(values)
        draws=rng.choice(values,(config['analysis']['bootstrap_repetitions'],n)).mean(1)
        contrast.update(difference=float(values.mean()),family_size=family,
            descriptive_95ci=np.quantile(draws,[.025,.975]).tolist() if n>1 else None,
            approximate_familywise_95ci=np.quantile(draws,[.05/(2*family),1-.05/(2*family)]).tolist() if n>1 else None,
            interpretation='Exploratory approximate seed-bootstrap interval; zero inclusion is not equivalence.')
    # Aggregate by matching seed across contexts; never treat rows as independent.
    aggregates=[]
    aggregate_groups=defaultdict(list)
    for c in contrasts:
        aggregate_groups[(c['protocol'],c['method'],c['control'],c['budget'])].append(c)
    for key,cs in aggregate_groups.items():
        common=set(cs[0]['seeds'])
        for c in cs:
            common &= set(c['seeds'])
        values=[np.mean([dict(zip(c['seeds'],c['differences']))[s] for c in cs]) for s in sorted(common)]
        if values:
            aggregates.append({'protocol':key[0],'method':key[1],'control':key[2],'budget':key[3],
                               'mean_difference':float(np.mean(values)),'paired_seeds':sorted(common),
                               'scope':'descriptive equal-context mean; inferential family consists of context contrasts only'})
    sensitivity=[]
    for key,items in sorted(groups.items()):
        protocol,case,controller,method,budget=key
        if protocol!='controller' or controller!='current':continue
        other=groups.get((protocol,case,'astar',method,budget),[])
        for metric in ('net_value','gain','goals_delta','collisions_delta'):
            a={r['seed']:r[metric] for r in items if metric in r}
            b={r['seed']:r[metric] for r in other if metric in r}
            paired=sorted(set(a)&set(b))
            if not paired:continue
            values=np.array([b[s]-a[s] for s in paired]);ci=None
            if len(values)>1:
                draws=descriptive_rng.choice(values,(config['analysis']['bootstrap_repetitions'],len(values))).mean(1)
                ci=np.quantile(draws,[.025,.975]).tolist()
            sensitivity.append({'case':case,'method':method,'budget':budget,'metric':metric,
                'paired_seeds':paired,'astar_minus_current':float(values.mean()),'descriptive_95ci':ci,
                'scope':'Secondary paired controller sensitivity; not an active-acquisition superiority test.'})
    return {'primary_budget':config['analysis']['primary_budget'],'summaries':summaries,'contrasts':contrasts,'aggregate_descriptive':aggregates,'controller_sensitivity':sensitivity,
            'note':'Only imported complete checkpoints; source hashes and execution provenance remain immutable. Wall times include compilation/load and are not controlled speed comparisons.'}


def render_episode(folder, destination, title, assignments, organization_metadata=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    destination.mkdir(parents=True,exist_ok=True)
    fields={name:next(k for k in read_json(folder/'chunks.json')['schema'] if k.endswith('.env_state.'+name))
            for name in ('pos','goal','map_data','goal_reached','move_term')}
    arrays=episode_arrays(folder,fields.values());count=len(arrays[fields['pos']]);frames=[]
    indices=sorted(set(range(0,count,2))|{count-1})
    for step in indices:
        fig,ax=plt.subplots(figsize=(6,5));grid=arrays[fields['map_data']][step]
        ax.imshow(grid,origin='lower',cmap='Greys',vmin=0,vmax=1,extent=(0,grid.shape[1],0,grid.shape[0]))
        for i,position in enumerate(arrays[fields['pos']][step]):
            color=plt.get_cmap('tab20')(i)
            history=arrays[fields['pos']][:step+1,i];valid=(history[:,0]>0)&(history[:,1]>0)
            ax.plot(history[valid,0],history[valid,1],color=color,lw=1)
            goal=arrays[fields['goal']][step,i];ax.scatter(*goal,marker='x',color=color)
            ax.annotate(f'M{assignments[i]}',goal,fontsize=6,color=color)
            if position[0]>0 and position[1]>0:
                radius=read_json(folder/'episode.json')['agent_radius']
                ax.add_patch(plt.Circle(position,radius,color=color,alpha=.8));ax.annotate(f'A{i}',position,fontsize=7)
        goals=int(arrays[fields['goal_reached']][:step+1].any(0).sum())
        collisions=int(arrays[fields['move_term']][:step+1].any(0).sum())
        ax.set_title(f'{title}\nstep {step}; {goals} goals; {collisions} robots collided',fontsize=9)
        ax.set_aspect('equal');fig.tight_layout();fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy()).convert('RGB'))
        if step==indices[-1]:
            fig.savefig(destination/'snapshot.pdf');frames[-1].save(destination/'snapshot.png')
        plt.close(fig)
    step_ms=round(1000*read_json(folder/'episode.json')['dt'])
    duration=[(indices[i+1]-s)*step_ms if i+1<len(indices) else step_ms for i,s in enumerate(indices)]
    frames[0].save(destination/'replay.gif',save_all=True,append_images=frames[1:],duration=duration,loop=0)
    n=len(assignments);per_group=n//2
    meta=organization_metadata or {'agent_groups':[i//per_group for i in range(n)],
        'agent_roles':[i//per_group for i in range(n)],'role_groups':[0,1],
        'permissions':[[i//per_group==g for i in range(n)] for g in range(2)]}
    groups=meta['agent_groups'];roles=meta['agent_roles'];role_groups=meta['role_groups'];permissions=meta['permissions']
    if len(groups)!=n or len(roles)!=n or any(not permissions[r][m] for r,m in zip(roles,assignments)):
        raise ValueError('Recorded role/commitment metadata inconsistent')
    text=['@moise "Recorded organization"','goal collective "Navigation goals"','scheme navigation collective',
          'plan collective = '+' || '.join(f'goal_{i}' for i in range(n))]
    for g in sorted(set(groups)):text.append(f'group group_{g}')
    for r,g in enumerate(role_groups):
        text.extend([f'role role_{r}',f'contains group_{g} role_{r} {roles.count(r)}..{roles.count(r)}'])
    for i in range(n):
        text.extend([f'goal goal_{i}',f'mission mission_{i}',f'goals mission_{i} goal_{i}'])
        for r in range(len(role_groups)):
            if permissions[r][i]:text.append(f'per role_{r} mission_{i} Any')
    for i,m in enumerate(assignments):
        text.extend([f'agent agent_{i}',f'plays agent_{i} role_{roles[i]} group_{groups[i]}',f'commits agent_{i} mission_{m}'])
    source=destination/'organization.moise';source.write_text('\n'.join(text+['@end'])+'\n')
    from moise_diagram import compile_file
    for extension in ('svg','pdf','png'):
        compile_file(source,destination/f'organization.{extension}',views=['oe'],key=True)
    return {'source_episode':str(folder),'steps':count,'assignments':assignments,
            'duration_ms':sum(duration),'trajectory_source':'recorded native states; no simulator calls'}


def figures(destination, stats):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for protocol in ('attribution','composition','controller'):
        selected=[s for s in stats['summaries'] if s['protocol']==protocol and (protocol!='controller' or s['budget']==stats['primary_budget']['controller'])]
        if not selected:continue
        cases=sorted({s['case'] for s in selected});metric='rmse' if protocol=='composition' else 'regret'
        fig,axes=plt.subplots(1,len(cases),figsize=(5*len(cases),4),squeeze=False)
        for ax,case in zip(axes[0],cases):
            group=[s for s in selected if s['case']==case]
            if protocol=='controller':
                controllers=sorted({s['controller'] for s in group});methods=sorted({s['method'] for s in group});width=.8/len(methods)
                for j,method in enumerate(methods):
                    points=[next((s for s in group if (s['controller'],s['method'])==(c,method)),None) for c in controllers]
                    valid=[(i,s) for i,s in enumerate(points) if s is not None]
                    ax.bar([i-.4+width/2+j*width for i,s in valid],[s[metric]['mean'] for i,s in valid],width,label=method)
                ax.set_xticks(range(len(controllers)),controllers)
            else:
                for method in sorted({s['method'] for s in group}):
                    points=sorted((s for s in group if s['method']==method),key=lambda s:s['budget'])
                    x=[s['budget'] for s in points];y=[s[metric]['mean'] for s in points]
                    ax.plot(x,y,marker='o',label=method)
                    if all(s[metric]['descriptive_95ci'] is not None for s in points):
                        ax.fill_between(x,[s[metric]['descriptive_95ci'][0] for s in points],[s[metric]['descriptive_95ci'][1] for s in points],alpha=.1)
                ax.set_xlabel('Total query budget')
            ax.set(title=case,ylabel=metric);ax.legend(fontsize=6)
        fig.tight_layout()
        for extension in ('png','pdf'):fig.savefig(destination/f'{protocol}.{extension}')
        plt.close(fig)
    controller=[s for s in stats['summaries'] if s['protocol']=='controller' and s['budget']==stats['primary_budget']['controller']]
    if controller:
        contexts=sorted({(s['case'],s['controller']) for s in controller});methods=sorted({s['method'] for s in controller});width=.8/len(methods)
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for ax,metric in zip(axes.flat,('net_value','gain','goals_delta','collisions_delta')):
            for j,method in enumerate(methods):
                rows=[(i,next((s for s in controller if (s['case'],s['controller'],s['method'])==(*c,method) and metric in s),None)) for i,c in enumerate(contexts)]
                rows=[(i,s) for i,s in rows if s is not None]
                ax.bar([i-.4+width/2+j*width for i,s in rows],[s[metric]['mean'] for i,s in rows],width,label=method)
            ax.set_xticks(range(len(contexts)),['/'.join(c) for c in contexts],rotation=15,ha='right');ax.set_ylabel(metric);ax.legend(fontsize=5)
        fig.tight_layout()
        for extension in ('png','pdf'):fig.savefig(destination/f'controller_effects.{extension}')
        plt.close(fig)


def paper_results(destination, stats, coverage):
    lines=[r'\subsection{Imported server assessment}',
           'This section is generated from verified server checkpoints. '+
           f"Coverage: {coverage['completed']}/{coverage['expected']} planned procedures. "+
           'Controllers are fixed; no behavioral training is performed.',
           r'\begin{center}\small\begin{tabular}{llrr}\hline',
           r'Protocol & Method & Budget & Mean metric \\\hline']
    aggregates=defaultdict(list)
    for s in stats['summaries']:
        metric='rmse' if s['protocol']=='composition' else 'regret'
        aggregates[(s['protocol'],s['method'],s['budget'],metric)].append(s[metric]['mean'])
    for (p,m,b,metric),values in sorted(aggregates.items()):
        lines.append(p+r' & '+m.replace('_',r'\_')+f' & {b} & {np.mean(values):.4f}'+r' \\')
    lines.extend([r'\hline\end{tabular}\end{center}',
                  'Entries equally weight recorded contexts. RMSE applies to held-out compositions; regret applies to organizational selection. Paired uncertainty and individual contexts are supplied in the accompanying statistics. No favorable result is assumed.'])
    if stats.get('assessment_kind')=='resource_pilot_not_hypothesis_evidence':
        lines.insert(1, 'Timing/storage pilot only. These measurements are not hypothesis evidence.')
    for protocol in ('attribution','composition','controller'):
        entries=[c for c in stats['contrasts'] if c['protocol']==protocol]
        if not entries:continue
        lines.extend([r'\begin{table}[t]\caption{Primary paired comparisons: '+protocol+r'. Negative favors active discovery; approximate familywise 95\% intervals.}\centering\small',
            r'\begin{tabular}{p{.30\linewidth}p{.24\linewidth}p{.30\linewidth}}\hline',
            r'Context & Method / control & Difference; interval \\\hline'])
        for c in entries:
            context=(c['case']+' / '+c['controller']).replace('_',' ')
            method=c['method'].replace('active','A').replace('__',' ')
            control=c['control'].replace('uniform','U').replace('rage','R').replace('__',' ')
            interval=c['approximate_familywise_95ci']
            ci=f'[{interval[0]:.3f}, {interval[1]:.3f}]' if interval is not None else 'not estimated (n<2)'
            lines.append(context+' & '+method+' / '+control+f" & {c['difference']:.3f}"+r'\newline '+ci+r' \\')
        lines.extend([r'\hline\end{tabular}\end{table}'])
    (destination/'paper_results.tex').write_text('\n'.join(lines)+'\n')


def analyze(root, render=False):
    root=Path(root).resolve();manifest=read_json(root/'run_manifest.json')
    if manifest['config']['version']=='augmentation-v1':
        from cora.reconfiguration.analysis import analyze as augmentation_analyze
        return augmentation_analyze(root,render)
    if manifest['config']['version']=='constrained-v2':
        from cora.constrained.analysis import analyze as constrained_analyze
        return constrained_analyze(root,render)
    if manifest['schema_version']!=1:
        raise ValueError('Unsupported analysis format')
    coverage=inventory(root);rows=[(name,read_json(root/name)) for name in coverage['results']]
    expected_keys=set()
    specifications={}
    for p in manifest['config']['profiles']:
        for seed in p['seeds']:
            for method in p['methods']:
                for budget in p['budgets']:
                    case=(p['protocol'],p['case'],p.get('controller','analytic'),seed,method,budget)
                    path=f"units/{p['protocol']}/{p['case']}/{p.get('controller','analytic')}/seed_{seed}/{method}/B_{budget}/result.json"
                    specifications[path]=case
    for relative,row in rows:
        key=(row['protocol'],row['case'],row['controller'],row['seed'],row['method'],row['budget'])
        if specifications.get(relative)!=key:
            raise ValueError('Result identity differs from the declared task')
        if key in expected_keys:
            raise ValueError('Duplicate scientific result')
        expected_keys.add(key)
    import importlib.metadata
    dependencies={'sources':{name:digest(Path(__file__).parent/name) for name in ('analysis.py','paper.py','storage.py','protocols.py')},
                  'python':platform.python_version(),'architecture':platform.machine(),
                  'packages':{name:importlib.metadata.version(name) for name in ('numpy','matplotlib','Pillow')}}
    if render:
        from cora.server.storage import ROOT, command
        dependencies['paper_sources']={p.name:digest(p) for p in (ROOT/'paper/aamas').glob('*') if p.is_file() and p.suffix in ('.tex','.cls','.bst')}
        dependencies['tools']={'pdflatex':command(['pdflatex','--version']),'graphviz':command(['dot','-V'])}
        try:dependencies['packages']['moise-diagram']=importlib.metadata.version('moise-diagram')
        except importlib.metadata.PackageNotFoundError:dependencies['packages']['moise-diagram']='unavailable'
    analysis_identity=identity({'inputs':{name:digest(root/name) for name,_ in rows},
                               'dependencies':dependencies,'render':render})
    local=(root/'import_receipts').exists()
    namespace='local_analyses' if local else 'analyses'
    destination=root/namespace/analysis_identity[:20]
    destination.mkdir(parents=True,exist_ok=True)
    if (destination/'COMPLETED.json').exists():
        from cora.server.storage import verify_unit
        verify_unit(destination)
        return destination
    atomic_json(destination/'provenance.json',{'analyzed_utc':now(),'analysis_source_sha256':digest(__file__),
                'execution_fingerprint':manifest['fingerprint'],'python':platform.python_version(),
                'platform':platform.platform(),'dependencies':dependencies,'analysis_location':'local_import' if local else 'server',
                'input_hashes':{name:digest(root/name) for name,_ in rows},'simulation_calls':0})
    stats=statistics(rows,manifest['config']);audit=audit_measurements(root,rows)
    stats['assessment_kind']='resource_pilot_not_hypothesis_evidence' if manifest.get('pilot') else 'fixed_protocol_assessment'
    atomic_json(destination/'statistics.json',stats);atomic_json(destination/'audit.json',audit)
    atomic_json(destination/'coverage.json',coverage)
    buffer=io.StringIO();writer=csv.writer(buffer)
    writer.writerow(['protocol','case','controller','method','budget','n','mean_regret','mean_rmse'])
    for s in stats['summaries']:
        writer.writerow([s[k] for k in ('protocol','case','controller','method','budget','n')]+[s.get(k,{}).get('mean','') for k in ('regret','rmse')])
    (destination/'statistics.csv').write_text(buffer.getvalue())
    figures(destination,stats);paper_results(destination,stats,coverage)
    links=[];media_records=[]
    if render:
        for profile in manifest['config']['profiles']:
            if profile['protocol']=='composition':
                continue
            first=profile['seeds'][0];last_budget=max(profile['budgets'])
            for relative,row in rows:
                if (row['protocol'],row['case'],row['controller'],row['seed'],row['budget'])!=(profile['protocol'],profile['case'],profile['controller'],first,last_budget):
                    continue
                task=(root/relative).parent;attempt=task/row['attempt'];selected=row['decision']['selected_index']
                measurements=attempt/'measurements.jsonl';episode=None
                if measurements.exists():
                    for line in measurements.read_text().splitlines():
                        r=json.loads(line)
                        if r['index']==selected:
                            episode=attempt/r['episode'];break
                reference=root/row['reference_path'];ref=read_json(reference/'values.json')
                if episode is None:
                    episode=reference/ref['episode_paths'][selected][0]
                dest=destination/'media'/row['protocol']/row['case']/row['controller']/row['method']
                media_records.append(render_episode(episode,dest,
                    f"{row['case']} / {row['controller']} / {row['method']} / seed {first}",ref['assignments'][selected]))
                link=str(dest.relative_to(destination));links.append(f'<h3>{html.escape(link)}</h3><img src="{link}/replay.gif" width="650"><p><a href="{link}/organization.svg">MOISE+ organization</a></p>')
        atomic_json(destination/'media_provenance.json',media_records)
    page='<meta charset="utf-8"><title>CORA server assessment</title><h1>Server assessment</h1>'
    page+=f'<p>Completed procedures: {coverage["completed"]}/{coverage["expected"]}. No new physical simulation during reconstruction.</p>'
    if manifest.get('pilot'):
        page+='<p><strong>Timing/storage pilot only; not hypothesis assessment.</strong></p>'
    page+='<p>Visual counters concern recorded pre-transition states; physical metrics also include the separately saved final state.</p>'
    page+='<p><a href="statistics.json">Statistics and paired intervals</a> · <a href="statistics.csv">CSV</a> · <a href="audit.json">Measurement audit</a> · <a href="paper_results.tex">LaTeX results</a></p>'
    for protocol in ('attribution','composition','controller'):
        if (destination/f'{protocol}.png').exists():
            page+=f'<img src="{protocol}.png" width="900">'
    (destination/'index.html').write_text(page+''.join(links))
    atomic_json(root/('local_analysis_index.json' if local else 'analysis_index.json'),{'latest':str(destination.relative_to(root)),
                'rendered':render,'coverage':coverage,'analysis_code_sha256':digest(__file__)})
    if render:
        from cora.server.paper import build_report
        build_report(root,destination,coverage)
    from cora.server.storage import seal
    seal(destination, {'rendered':render,'coverage':coverage,'simulation_calls':0})
    print(destination/'index.html')
    return destination

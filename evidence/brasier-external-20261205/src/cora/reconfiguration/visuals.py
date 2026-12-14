"""Render only recorded arrays; no environment/controller imports."""
from pathlib import Path
import math
import numpy as np
from cora.server.storage import read_json,atomic_json,verify_unit


def frames(folder,limit=12):
    folder=Path(folder);index=read_json(folder/'chunks.json');h=index['recorded_steps'];stride=max(1,math.ceil(h/limit))
    for chunk in index['chunks']:
        with np.load(folder/chunk['file'],allow_pickle=False) as z:data={k:z[k] for k in z.files}
        constants={}
        for name,link in chunk.get('constants',{}).items():
            with np.load(folder/link['file'],allow_pickle=False) as z:constants[name]=z[link['key']]
        for j in range(chunk['steps']):
            t=chunk['start']+j
            if t%stride and t!=h-1:continue
            yield t,{**constants,**{k:v[j] for k,v in data.items()}}


def render_episode(folder,output,title,domain):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    folder=Path(folder);verify_unit(folder);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    images=[]
    for step,arrays in frames(folder):
        def state(field):
            keys=[k for k in arrays if "['state']" in k and k.endswith('.'+field)]
            if len(keys)!=1:raise ValueError('Recorded field missing or ambiguous: '+field)
            return arrays[keys[0]]
        fig,ax=plt.subplots(figsize=(6,5))
        if domain=='brasier':
            terrain=state('terrain');intensity=state('intensity')
            ax.imshow(terrain,cmap='terrain',vmin=0,vmax=11)
            ax.imshow(np.ma.masked_where(intensity<=0,intensity),cmap='hot',vmin=0,vmax=3,alpha=.7)
            for field,marker,label in [('drone_pos','^','D'),('ff_pos','s','E')]:
                positions=state(field);ax.scatter(positions[:,1],positions[:,0],marker=marker,s=70,edgecolors='black')
                for i,p in enumerate(positions):ax.annotate(label+str(i),(p[1],p[0]),xytext=(4,4),textcoords='offset points')
        else:
            grid=state('map_data');ax.imshow(grid,cmap='Greys',origin='lower')
            pos=state('pos');goal=state('goal');ax.scatter(goal[:,0],goal[:,1],marker='x',c=np.arange(len(pos)),cmap='tab20')
            ax.scatter(pos[:,0],pos[:,1],s=70,c=np.arange(len(pos)),cmap='tab20',edgecolors='black')
            for i,p in enumerate(pos):ax.annotate(str(i),p,xytext=(3,3),textcoords='offset points')
        ax.set_title(title+'\nrecorded step '+str(step));ax.set_aspect('equal');fig.tight_layout();fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy()).convert('RGB'));plt.close(fig)
    if not images:raise ValueError('No complete recorded frames')
    images[-1].save(output/'snapshot.png');images[0].save(output/'replay.gif',save_all=True,append_images=images[1:],duration=120,loop=0)
    atomic_json(output/'provenance.json',{'source_episode':str(folder),'frames':len(images),'simulation_calls':0,
        'pairing':'individual recorded episode; different methods are not asserted to share physical randomness'})


def render_examples(root,rows,destination):
    root=Path(root);destination=Path(destination);records=[]
    # First declared scene and budget, not a favorable outcome selection.
    for case,controller in sorted({(r['case'],r['controller']) for r in rows if r['domain']!='analytic'}):
        rs=sorted([r for r in rows if (r['case'],r['controller'])==(case,controller) and r['method'] in ('box_greedy','uniform_bias')],key=lambda r:(r['seed'],r['budget'],r['method']))
        chosen={}
        for r in rs:
            if r['method'] in chosen:continue
            chosen[r['method']]=r
        for method,r in chosen.items():
            from .protocols import result_path
            p={'protocol':'augmentation','case':case,'controller':controller}
            task=(root/result_path(p,r['seed'],method,r['budget'])).parent
            result=read_json(task/'result.json');attempt_name=result['attempt']
            logs=[task/attempt_name/'measurements.jsonl']
            logs=[p for p in logs if p.is_file()]
            if not logs:continue
            measurements=[__import__('json').loads(line) for line in logs[-1].read_text().splitlines()]
            if not measurements:continue
            # Find a real proposal/confirmation episode; never substitute a
            # fictional selected-plan trajectory when the procedure abstained.
            event=next((e for e in measurements if e['phase']=='confirmation'),measurements[0]);value=read_json(root/event['source']/'value.json')
            if not value.get('physical_episode'):continue
            output=destination/(case+'_'+controller)/method
            render_episode(root/value['physical_episode'],output,method+' / '+case+' / '+event['phase'],r['domain'])
            records.append({'case':case,'controller':controller,'method':method,'seed':r['seed'],'budget':r['budget'],'recorded_organization':event['organization_index'],
                            'selected_organization':r['decision']['selected_index'],'source_phase':event['phase'],'selected_plan_replay_claimed':False})
            _moise(r['public_metadata'],event['organization_index'],output)
    destination.mkdir(parents=True,exist_ok=True);atomic_json(destination/'selection.json',{'rule':'first seed/budget per method; first confirmation episode else first proposal; no favorable selection','records':records})


def _moise(public,index,output):
    view=public.get('organization_view')
    if not view:return
    from moise_diagram import compile_file
    assignment=view['assignments'][index];roles=view['agent_roles'];n=len(assignment)
    missions=sorted({m for row in view['permissions'] for m in row})
    text=['@moise "Recorded commitment entity"']
    for g in sorted(set(view['role_groups'])):text += [f'group group_{g}']
    for m in missions:text += [f'goal goal_{m}',f'scheme scheme_{m} goal_{m}',f'mission mission_{m}',f'goals mission_{m} goal_{m}']
    for r,name in enumerate(view['roles']):
        count=roles.count(r);text += [f'role {name}',f'contains group_{view["role_groups"][r]} {name} {count}..{count}']
        for m in view['permissions'][r]:text += [f'per {name} mission_{m} Any']
    for i,m in enumerate(assignment):
        role=view['roles'][roles[i]]
        if m not in view['permissions'][roles[i]]:raise ValueError('Recorded mission violates role permissions')
        text += [f'agent agent_{i}',f'plays agent_{i} {role} group_{view["agent_groups"][i]}',f'commits agent_{i} mission_{m}']
    source=output/'organization.moise';source.write_text('\n'.join(text+['@end'])+'\n')
    compile_file(source,output/'organization.svg',views=['oe'],key=True)
    atomic_json(output/'organization_view.json',{'representation':'actual fixed role adoptions and permitted missions recorded by native adapter','coupled_constraints_not_encoded_as_independent_permissions':True})

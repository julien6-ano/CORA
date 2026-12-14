"""Figures and matched replay panels from persisted observations only."""
from pathlib import Path
import numpy as np
from cora.server.storage import read_json,atomic_json


def scientific_figures(root,destination,rows,config):
    import matplotlib.pyplot as plt
    assets=[]
    def save(fig,name):
        fig.tight_layout()
        for ext in ('pdf','png'):fig.savefig(destination/f'{name}.{ext}')
        plt.close(fig);assets.append(name+'.png')
    # Selection is fixed by declared profile order, first seed and primary budget.
    for study in ('identifiability','enrichment','implicit'):
        selected=[r for r in rows if r['protocol']==study]
        if not selected:continue
        if study=='implicit':
            fig,axes=plt.subplots(1,2,figsize=(8,3))
            for case in sorted({r['case'] for r in selected}):
                group=[r for r in selected if r['case']==case]
                d=group[0]['implicit_certificate']['dimension']
                axes[0].scatter([d]*len(group),[r['elapsed_seconds'] for r in group],label=case)
                axes[1].scatter(d,group[0]['implicit_certificate']['rank'])
            axes[0].set(xlabel='Feature dimension',ylabel='Exact computation seconds');axes[0].legend()
            axes[1].set(xlabel='Feature dimension',ylabel='Certified executable rank')
            save(fig,'implicit_exactness_cost');continue
        profile=next(p for p in config['profiles'] if p['protocol']==study)
        method='active' if study=='identifiability' else 'active_local'
        row=next((r for r in selected if (r['case'],r['controller'],r['seed'],r['budget'],r['method'])==
            (profile['case'],profile['controller'],profile['seeds'][0],config['analysis']['primary_budget'][study],method)),None)
        if row is None:continue
        if study=='enrichment':
            structure=row.get('decision',{}).get('structure')
            if not structure:continue
            events=structure['events'];fig,axes=plt.subplots(len(events),1,figsize=(8,3*len(events)),squeeze=False)
            for ax,event in zip(axes[:,0],events):
                cs=event['candidates'];ax.bar([str(c['pair']) for c in cs],[c['score'] for c in cs],
                  color=['tab:green' if c['pair']==event['selected_pair'] else 'tab:gray' for c in cs])
                ax.axhline(0,color='black',lw=.8);ax.set(ylabel='Fixed penalized RSS score',title=f'Iteration {event["iteration"]}; selected {event["selected_pair"]}')
            save(fig,'enrichment_selection');continue
        ref=read_json(root/row['reference_path']/'values.json');truth=np.array(ref['values']);pred=np.array(row['decision']['predictions_before_confirmation'])
        mask=np.array(ref['diagnostics']['value_identifiable']);fig,ax=plt.subplots(figsize=(5,4))
        for good,label in ((True,'Identifiable'),(False,'Unidentifiable')):
            ids=mask==good
            if ids.any():ax.scatter(truth[ids],pred[ids],s=12,label=label)
        lo=min(truth.min(),pred.min());hi=max(truth.max(),pred.max());ax.plot([lo,hi],[lo,hi],'k--',lw=.8)
        ax.set(xlabel='Private reference value',ylabel='Prediction saved before confirmation');ax.legend();save(fig,'predictions_before_confirmation')
    # First declared context possessing ambiguity, never selected by its outcome.
    for profile in config['profiles']:
        if profile['protocol']!='identifiability':continue
        refroot=root/'references'/profile['protocol']/profile['case']/profile['controller']/f'seed_{profile["seeds"][0]}'
        if not (refroot/'values.json').exists():continue
        ref=read_json(refroot/'values.json');w=ref['diagnostics'].get('witnesses',{})
        if not w:continue
        target=int(min(w,key=int));witness=w[str(target)];fig,axes=plt.subplots(1,2,figsize=(8,3))
        axes[0].bar(range(len(witness['direction'])),witness['direction']);axes[0].set(xlabel='Feature coordinate',ylabel='Null direction')
        axes[1].bar(['Max observed residual','Target contrast change'],[witness['max_experiment_residual'],witness['contrast_change']]);axes[1].set_title('Recorded algebraic ambiguity witness')
        save(fig,'ambiguity_witness');break
    return assets


def matched_panels(left,right,destination):
    """Combine already rendered matched episodes; preserve frame durations."""
    from PIL import Image,ImageSequence
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    with Image.open(left/'replay.gif') as a,Image.open(right/'replay.gif') as b:
        aa=[(im.convert('RGB').copy(),im.info.get('duration',100)) for im in ImageSequence.Iterator(a)]
        bb=[(im.convert('RGB').copy(),im.info.get('duration',100)) for im in ImageSequence.Iterator(b)]
    if len(aa)!=len(bb) or [d for _,d in aa]!=[d for _,d in bb]:raise ValueError('Matched replay timelines differ')
    frames=[]
    for (a,_),(b,_) in zip(aa,bb):
        image=Image.new('RGB',(a.width+b.width,max(a.height,b.height)),'white');image.paste(a,(0,0));image.paste(b,(a.width,0));frames.append(image)
    frames[0].save(destination/'comparison.gif',save_all=True,append_images=frames[1:],duration=[d for _,d in aa],loop=0)
    frames[-1].save(destination/'comparison.png');frames[-1].save(destination/'comparison.pdf')
    atomic_json(destination/'sources.json',{'left':str(left),'right':str(right),'frames':len(frames),'simulation_calls':0})

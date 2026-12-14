"""Automated hypothesis coverage on exact synthetic intervention problems.
Frozen sequential evidence remains in fixed-missions-v2; no MARL training.
"""
import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from cora.benchmarks.problems import SyntheticTrial, encode
from cora.benchmarks.methods import run_method
from cora.features import FeatureEncoder
from cora.benchmarks.statistics import summarize

ROOT=Path(__file__).resolve().parents[3]


def json_scalar(value):
    """Preserve numeric diagnostic types in JSON rather than stringifying them."""
    if isinstance(value,np.generic):return value.item()
    raise TypeError(f'Unsupported diagnostic type: {type(value).__name__}')


def prepare(condition,seed):
    config={'edits':condition.get('edits',4),'interaction_order':condition.get('order',2),
            'density':.7,'noise':condition.get('noise',.2),'edit_cost':condition.get('cost',.15),
            'forbidden_pairs':condition.get('forbidden_pairs',[]),'shift_magnitude':1.}
    trial=SyntheticTrial(config,seed,condition.get('scenario','sparse'))
    if condition.get('extra_edges'):
        trial.public=replace(trial.public,family=FeatureEncoder.from_hyperedges(config['edits'],(tuple(range(config['edits'])),)).family)
    settings={'ridge':.01,'diagnostic_scale':condition.get('radius',1.),'experiment_cost_weight':0.}
    if 'query_order' in condition:
        settings['experimental_indices']=np.flatnonzero(trial.public.valid & (trial.public.bits.sum(1)<=condition['query_order'])).tolist()
    return trial,settings


def execute(config_path,output,smoke=False,dry=False):
    source=Path(config_path);config=json.loads(source.read_text());output=Path(output)
    seeds=config['seeds'][:1] if smoke else config['seeds'];budgets=[2,4] if smoke else config['budgets']
    conditions=config['conditions'];methods=config['methods']
    plan={'conditions':len(conditions),'seeds':len(seeds),'methods':len(methods),'budgets':budgets,'expected_rows':len(conditions)*len(seeds)*len(methods)*len(budgets),'training_steps':0,'output':str(output)}
    if dry:print(json.dumps(plan,indent=2));return
    fingerprint=hashlib.sha256(source.read_bytes()+Path(__file__).read_bytes()+(ROOT/'src/cora/benchmarks/methods.py').read_bytes()+(ROOT/'src/cora/benchmarks/problems.py').read_bytes()+(ROOT/'src/cora/benchmarks/validated_selection.py').read_bytes()+(ROOT/'src/cora/benchmarks/contrast_confirmation.py').read_bytes()+(ROOT/'src/cora/benchmarks/published_baselines.py').read_bytes()+(ROOT/'src/cora/benchmarks/model_audit.py').read_bytes()+(ROOT/'src/cora/benchmarks/rage.py').read_bytes()+(ROOT/'src/cora/vendor/rage_upstream.py').read_bytes()+json.dumps(plan,sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True,exist_ok=True);manifest=output/'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text())['fingerprint']!=fingerprint:raise ValueError('Source/config changed: use a new output directory')
    elif any(output.iterdir()):raise ValueError('Unrecognized nonempty output directory')
    manifest.write_text(json.dumps({**plan,'fingerprint':fingerprint,'config':config,'purpose':'controlled synthetic hypothesis tests, not native validation','confidence':'diagnostic, not certified'},indent=2)+'\n')
    rows=[]
    for condition in conditions:
        for seed in seeds:
            trial,settings=prepare(condition,seed)
            settings.update({'validation_noise_established':True,'validation_noise_proxy':trial.public.noise_scale,'validation_delta':config.get('validation_delta',.05),'validation_fraction':config.get('validation_fraction',.5),'validation_observe':trial.observe_deployment,'validation_exact_features':condition.get('scenario','sparse')!='misspecified'})
            public=trial.public;net=trial.truth-public.costs;best=float(net[public.valid].max())
            folder=output/condition['id']/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
            # Oracle diagnostics are saved only after the public problem is prepared.
            x=encode(public.bits,public.family)
            model_bias=float(np.max(np.abs(x @ np.linalg.lstsq(x,trial.reference_truth,rcond=None)[0]-trial.reference_truth)))
            (folder/'oracle.json').write_text(json.dumps({'truth':trial.truth.tolist(),'reference_truth':trial.reference_truth.tolist(),'costs':public.costs.tolist(),'valid':public.valid.tolist(),'family':public.family,'structural_projection_residual':model_bias,'synthetic_metadata':trial.metadata},indent=2)+'\n')
            for method in methods:
                path=folder/f'{method}.json'
                if path.exists():saved=json.loads(path.read_text());decisions,logs=saved['decisions'],saved['experiments']
                else:
                    start=time.perf_counter();decisions,logs=run_method(method,public,trial.observe,budgets,seed,settings)
                    saved={'decisions':decisions,'experiments':logs,'elapsed_seconds':time.perf_counter()-start}
                    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(saved,indent=2,default=json_scalar)+'\n');tmp.replace(path)
                for d in decisions:
                    budget=d['budget'];idx=d['selected_index'];seen={l['index'] for l in logs if (l['checkpoint']==budget if 'checkpoint' in l else l['step']<=budget)}
                    heldout=[i for i in np.flatnonzero(public.valid) if public.bits[i].sum()>1 and i not in seen]
                    pred=np.asarray(d['predictions']) if d['predictions'] is not None else None
                    radius=np.asarray(d['diagnostic_radius']) if pred is not None else None
                    rows.append({'condition':condition['id'],'seed':seed,'method':method,'budget':budget,'decision_certified':d['certified'],'confirmation_lower_bound':d.get('validation',{}).get('lower_bound') if d.get('validation') else None,'queries':d['queries'],'regret':best-float(net[idx]),'net_gain':float(net[idx]-net[public.noop]),'harmful':bool(net[idx]<net[public.noop]),'noop':idx==public.noop,'constraint_satisfied':bool(public.valid[idx]),'heldout_compounds':len(heldout),'heldout_rmse':float(np.sqrt(np.mean((pred[heldout]-trial.truth[heldout])**2))) if pred is not None and heldout else None,'coverage':bool(np.all(np.abs(pred[public.valid]-trial.truth[public.valid])<=radius[public.valid])) if pred is not None else None,'effect_rmse':float(np.sqrt(np.mean(((pred[public.valid]-pred[public.noop])-(trial.truth[public.valid]-trial.truth[public.noop]))**2))) if pred is not None else None,'experiment_cost':d['experiment_cost'],'identifiable_values':sum(d.get('value_identifiable',[])),'rank':d['rank'],'parameters':len(public.family),'structural_bias':model_bias,'wall_seconds':d['wall_seconds']})
    with (output/'results.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summaries=[]
    for c in conditions:
        for method in methods:
            for budget in budgets:
                group=[r for r in rows if r['condition']==c['id'] and r['method']==method and r['budget']==budget]
                summaries.append({'condition':c['id'],'method':method,'budget':budget,'regret':summarize([r['regret'] for r in group],replicates=1000),'harm_rate':np.mean([r['harmful'] for r in group]),'abstention':np.mean([r['noop'] for r in group]),'harm_rate_given_adoption':float(np.mean([r['harmful'] for r in group if not r['noop']])) if any(not r['noop'] for r in group) else None})
    (output/'statistics.json').write_text(json.dumps(summaries,indent=2)+'\n')
    pairs=[]
    random=np.random.default_rng(832)
    for c in conditions:
        for budget in budgets:
            for comparator in methods:
                if comparator=='cora':continue
                delta=[]
                for seed in seeds:
                    matched={r['method']:r['regret'] for r in rows if r['condition']==c['id'] and r['seed']==seed and r['budget']==budget}
                    if 'cora' in matched:delta.append(matched['cora']-matched[comparator])
                if not delta:continue
                values=np.asarray(delta)
                ci=None if len(values)<2 else np.quantile(random.choice(values,(2000,len(values))).mean(1),[.025,.975]).tolist()
                pairs.append({'condition':c['id'],'budget':budget,'comparator':comparator,'mean_difference_cora_minus_comparator':float(values.mean()),'paired_seed_bootstrap_ci':ci,'interpretation':'descriptive interval; no multiple-comparison significance claim'})
    (output/'paired_comparisons.json').write_text(json.dumps(pairs,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(6,3,figsize=(15,22))
    for ax,c in zip(axes.flat,conditions):
        for method in methods:
            values=[s['regret']['mean'] for s in summaries if s['condition']==c['id'] and s['method']==method]
            ax.plot(budgets,values,label=method)
        ax.set(title=c['id'],xlabel='Queries',ylabel='Mean regret')
    axes.flat[0].legend(fontsize=6)
    for ax in list(axes.flat)[len(conditions):]:ax.axis('off')
    fig.tight_layout();fig.savefig(output/'coverage.png',dpi=120);fig.savefig(output/'coverage.pdf');plt.close(fig)
    (output/'audit.json').write_text(json.dumps({'complete':len(rows)==plan['expected_rows'],'rows':len(rows),'expected_rows':plan['expected_rows'],'all_constraints_satisfied':all(r['constraint_satisfied'] for r in rows),'no_training':True},indent=2)+'\n')
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>Hypothesis coverage</h1><p>Controlled synthetic experiments. Exact evaluation oracle, diagnostic confidence, no native or MARL claim.</p><img width="100%" src="coverage.png"><p><a href="results.csv">Metrics</a> · <a href="statistics.json">Statistics</a> · <a href="audit.json">Coverage audit</a></p>')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',default=str(ROOT/'configs/hypothesis_coverage.json'));p.add_argument('--output',default='outputs/hypothesis-coverage');p.add_argument('--smoke',action='store_true');p.add_argument('--dry-run',action='store_true');a=p.parse_args();execute(a.config,a.output,a.smoke,a.dry_run)

if __name__=='__main__':main()

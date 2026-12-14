#!/usr/bin/env python3
"""Post-hoc fixed-weight paired affine CORA on sealed BRASIER banks."""
from __future__ import annotations
import argparse, glob, hashlib, json, os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from cora.reconfiguration.paired_affine import paired_affine_intervals
from cora.reconfiguration.paired_concentration import paired_intervals

ROOT=Path(__file__).resolve().parents[1]
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,obj): path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def task(path):
    p=Path(path); scene=json.loads((p/'scene.json').read_text()); orig=json.loads((p/'result.json').read_text())
    with np.load(p/'raw_banks.npz') as data:
        idx=data['observations_indices'].astype(int); values=data['observations_normalized_return']
        if idx.tolist()!=scene['experiments'] or not np.allclose(values.mean(axis=1),scene['means'],atol=1e-12):
            raise ValueError('Observation bank differs from scene public inputs')
        if values.shape!=(len(idx),64): raise ValueError('Expected fixed n=64 in observation bank')
        # Reference data are accessed only after all selector calls below.
        decisions={}
        for method in ('hoeffding','bernstein'):
            decisions[method]=paired_affine_intervals(scene['features'],scene['experiments'],values,scene['costs'],
                scene['structural_bound'],baseline=scene['baseline'],targets=scene['targets'],delta=.05,method=method)
        direct={}
        base=int(np.flatnonzero(idx==scene['baseline'])[0])
        for method in ('hoeffding','bernstein'):
            q=paired_intervals(values,base,delta=.05,method=method)
            candidates=[(0.,scene['baseline'])]+[(float(l-scene['costs'][idx[i]]),int(idx[i])) for i,l in zip(q['indices'],q['lower']) if idx[i] in scene['targets']]
            best=max(v for v,_ in candidates)
            direct[method]=scene['baseline'] if best<=1e-8 else min(i for v,i in candidates if v>=best-1e-8)
    # Independent reference estimates are evaluated only after selection.
    ref=np.asarray(scene['reference_means']); rr=np.asarray(scene['metadata']['reference_radii']); costs=np.array([np.inf if v is None else v for v in scene['costs']]); b=scene['baseline']; gain=ref-ref[b]-costs; gain[b]=0.
    reference_opt=max(gain[t] for t in scene['targets'])
    methods={k:v['suggested_index'] for k,v in decisions.items()}
    methods.update({'paired_direct_'+k:v for k,v in direct.items()})
    methods.update({'historical_'+k:v for k,v in orig['selection']['methods'].items()})
    evaluations={}
    for key,i in methods.items():
        i=int(i); spread=0 if i==b else rr[i]+rr[b]
        evaluations[key]={'selected':i,'untested':i not in scene['experiments'],'abstained':i==b,
         'point_gain':float(gain[i]),'point_regret':float(reference_opt-gain[i]),
         'point_harm':bool(gain[i]<-1e-8),
         'harm_class':'harmful' if gain[i]+spread < -1e-8 else 'not_harmful' if gain[i]-spread>=-1e-8 else 'uncertain'}
    for key,v in decisions.items():
        coverage=[]; point=[]
        for row in v['intervals']:
            if not row['identifiable']:continue
            i=row['target']; spread=0 if i==b else rr[i]+rr[b]; lo,hi=gain[i]-spread,gain[i]+spread
            coverage.append('covered' if row['lower']-1e-8<=lo and hi<=row['upper']+1e-8 else 'violated' if hi<row['lower']-1e-8 or lo>row['upper']+1e-8 else 'uncertain')
            point.append(row['lower']-1e-8<=gain[i]<=row['upper']+1e-8)
        v['reference_evaluation']={'simultaneous_class':'violated' if 'violated' in coverage else 'covered' if all(c=='covered' for c in coverage) else 'uncertain','point_simultaneous_coverage':all(point),
             'mean_width_nonbaseline':float(np.mean([r['upper']-r['lower'] for r in v['intervals'] if r['identifiable'] and r['target']!=b]))}
    old=[r for r in orig['selection']['affine']['intervals'] if r['identifiable'] and r['target']!=b]
    return {'context':scene['context'],'seed':scene['scene_seed'],'access':scene['metadata']['access'],
       'source_bank_sha256':scene['metadata']['raw_banks_sha256'],
       'historical_mean_width_nonbaseline':float(np.mean([r['upper']-r['lower'] for r in old])),
       'decisions':decisions,'evaluation':evaluations}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--workers',type=int,default=4); args=ap.parse_args()
    if args.workers<1:raise ValueError('workers must be positive')
    args.output.mkdir(parents=True,exist_ok=False)
    conf=json.loads((ROOT/'configs/prospective_final_v1.json').read_text())
    expected={(c,s,a) for c in ('forecast_day','open_season') for s in conf['scene_seeds'] for a in ('full','restricted')}
    tasks=[];seen=set();manifest_hashes={}
    for path in sorted(glob.glob(str(ROOT/'outputs/prospective_grid5000/cora-prospective-final-*/remote/output/brasier/*/*/*/scene.json'))):
        p=Path(path).parent;scene=json.loads((p/'scene.json').read_text());key=(scene['context'],scene['scene_seed'],scene['metadata']['access'])
        if key not in expected or key in seen:raise ValueError('Unexpected or duplicate scene '+str(key))
        seen.add(key)
        out=p.parents[3];manifest_path=out/'manifest.json';manifest=json.loads(manifest_path.read_text())
        if manifest['status']!='complete':raise ValueError('Shard incomplete')
        for name in ('scene.json','result.json','raw_banks.npz'):
            f=p/name; relative=str(f.relative_to(out))
            if manifest['artifacts_sha256'].get(relative)!=sha(f):raise ValueError('Artifact checksum mismatch '+str(f))
        if scene['metadata']['raw_banks_sha256']!=sha(p/'raw_banks.npz'):raise ValueError('Scene bank checksum mismatch')
        manifest_hashes[str(manifest_path)]=sha(manifest_path);tasks.append(str(p))
    if seen!=expected:raise ValueError('Missing scenes: '+str(expected-seen))
    source=[ROOT/'scripts/analyze_brasier_paired_affine.py',ROOT/'src/cora/reconfiguration/paired_affine.py',ROOT/'src/cora/reconfiguration/paired_concentration.py',ROOT/'src/cora/reconfiguration/box_reconstruction.py']
    hashes={str(p):sha(p) for p in source}
    dump(args.output/'protocol.json',{'status':'post-hoc exploration on already inspected final banks','world_count_per_context_access':len(conf['scene_seeds']),
       'contrasts':'all reachable targets with fixed weights from features and public bounds, including structural radius',
       'fixed_n':64,'delta_per_method_scene':.05,'methods':['hoeffding','bernstein'],'data_input':'only observation partition for selection',
       'sampling':'common scene-conditional independent identically distributed episode streams, paired across organizations; bounded returns [0,1]',
       'comparisons':'historical affine box, paired Hoeffding, paired empirical Bernstein; paired direct-observed, status quo, point prediction, observed sample mean',
       'multiplicity':'union across target family per method and scene; no joint guarantee across methods, scenes or post-hoc method choice',
       'structural':'eta fixed at historical 0.1; H3 not established on BRASIER',
       'reference':'independent finite MC reference, its uncertainty retained; no true deployment guarantee',
       'source_sha256':hashes,'shard_manifest_sha256':manifest_hashes})
    with ProcessPoolExecutor(max_workers=args.workers) as executor: rows=list(executor.map(task,tasks,chunksize=1))
    if len(rows)!=len(expected) or {str(p):sha(p) for p in source}!=hashes:raise RuntimeError('Missing data or source changed during run')
    groups=defaultdict(list)
    for r in rows:groups[(r['context'],r['access'])].append(r)
    summary=[]
    for (context,access),r in sorted(groups.items()):
        methods={}
        for method in r[0]['evaluation']:
            e=[v['evaluation'][method] for v in r]
            methods[method]={'abstained':sum(v['abstained'] for v in e),'untested':sum(v['untested'] for v in e),
                'point_harm':sum(v['point_harm'] for v in e),'harm_class':{s:sum(v['harm_class']==s for v in e) for s in ('harmful','not_harmful','uncertain')},
                'mean_point_regret':float(np.mean([v['point_regret'] for v in e]))}
        metrics={}
        for method in ('hoeffding','bernstein'):
            z=[v['decisions'][method]['reference_evaluation'] for v in r]
            metrics[method]={'mean_width_nonbaseline':float(np.mean([v['mean_width_nonbaseline'] for v in z])),
                'simultaneous_reference_class':{s:sum(v['simultaneous_class']==s for v in z) for s in ('covered','violated','uncertain')},
                'simultaneous_point_coverage':sum(v['point_simultaneous_coverage'] for v in z)}
        summary.append({'context':context,'access':access,'n':len(r),'methods':methods,'paired_intervals':metrics,
            'historical_mean_width_nonbaseline':float(np.mean([v['historical_mean_width_nonbaseline'] for v in r]))})
    dump(args.output/'rows.json',rows);dump(args.output/'summary.json',summary)
    dump(args.output/'completion.json',{'status':'complete','scene_analyses':len(rows),'source_unchanged':True,
        'artifacts_sha256':{p.name:sha(p) for p in args.output.iterdir() if p.is_file()}})
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()

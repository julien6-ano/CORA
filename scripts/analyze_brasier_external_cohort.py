#!/usr/bin/env python3
"""Audit and analyze the complete pre-frozen 80-territory external comparison.

Always audits the entire cohort before loading any reference return for decision
analysis. A reference pairwise interval is calculated after every selection and
propagated into a scene-bootstrap interval. H3 remains assumed, not established.
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from cora.reconfiguration.confirmatory_analysis import paired_scene_bootstrap
from replay_brasier_external_baselines import decide,public_problem,paired_radius
from cora.reconfiguration.physical import NativeAdapter

ROOT=Path(__file__).resolve().parents[1]
METHODS=('conditioned','best_observed','point_estimate','status_quo','rage_budgeted','alieva_single_phase','od_linbai','sequential_halving')
COMPARATORS=('rage_budgeted','alieva_single_phase','od_linbai','sequential_halving')
VIEWS=('all_36','common_11')


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def audit(protocol_path,input_root):
    p=Path(protocol_path); protocol=json.loads(p.read_text()); total=0
    if protocol['stage']!='sealed before new data' or any(len(v)!=40 for v in protocol['seeds'].values()):
        raise ValueError('Wrong protocol or scene count')
    if len(set(sum(protocol['seeds'].values(),[])))!=80:raise ValueError('Duplicated scene IDs')
    expected=[]
    for context,seeds in protocol['seeds'].items():
        for seed in seeds:
            folder=Path(input_root)/str(seed); expected.append(seed)
            manifest=json.loads((folder/'manifest.json').read_text())
            if (manifest['status']!='complete' or manifest['context']!=context or manifest['seed']!=seed or
                manifest['protocol_sha256']!=digest(p) or manifest['bank_sha256']!=digest(folder/'banks.npz')):
                raise ValueError('Invalid unit integrity: '+str(seed))
            keys=manifest['episode_keys']; obs=keys['observations']; ref=keys['reference']; cal=keys['calibration']
            if (len(obs)!=2816 or len(ref)!=4096 or len(set(obs))!=len(obs) or len(set(ref))!=len(ref)
                or set(obs)&set(ref) or set(cal)&(set(obs)|set(ref))):raise ValueError('Overlapping or invalid keys')
            with np.load(folder/'banks.npz',allow_pickle=False) as data:
                if (data['observations_indices'].tolist()!=manifest['experiments'] or
                    data['reference_indices'].tolist()!=list(range(36)) or
                    data['observations_normalized_return'].shape!=(11,2816) or
                    data['reference_normalized_return'].shape!=(36,4096)):
                    raise ValueError('Invalid bank shape or ordering')
                for name in ('observations_normalized_return','reference_normalized_return'):
                    values=data[name]
                    if not np.isfinite(values).all() or np.any((values<0)|(values>1)):raise ValueError('Invalid support')
            total+=1
    directories={int(x.name) for x in Path(input_root).iterdir() if x.is_dir() and x.name.isdigit()}
    if directories!=set(expected):raise ValueError('Missing or extraneous units')
    return {'status':'complete','verified_units':total,'protocol_sha256':digest(p),'seeds_unique':True,
            'note':'Hashes, keys, shapes, supports audited; this does not prove iid noise or model bound.'}


def analyze(protocol_path,input_root,output):
    protocol=json.loads(Path(protocol_path).read_text())
    for path,sha in protocol['sources_sha256'].items():
        if digest(ROOT/path)!=sha:raise ValueError('Analysis source differs from seal: '+path)
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    audit_report=audit(protocol_path,input_root)
    (output/'audit.json').write_text(json.dumps(audit_report,indent=2)+'\n')
    rows=[]
    for context,seeds in protocol['seeds'].items():
        for seed in seeds:
            folder=Path(input_root)/str(seed); manifest=json.loads((folder/'manifest.json').read_text())
            profile={'domain':'brasier','context':context,'controller':'scripted_fixed'}
            cfg={'gamma':1.,'horizon':{'brasier':120},'edit_cost':.25,'chunk_steps':120}
            adapter=NativeAdapter(profile,cfg,seed)
            if ([list(x) for x in adapter.states]!=manifest['states'] or
                not np.array_equal(adapter.features,manifest['features']) or
                not np.allclose(adapter.costs,manifest['costs'],atol=1e-12,rtol=0) or
                adapter.assignments.tolist()!=manifest['assignments']):raise ValueError('Reconstructed public metadata mismatch')
            experiments=manifest['experiments']
            with np.load(folder/'banks.npz',allow_pickle=False) as data:
                observations=data['observations_normalized_return'].copy(); choices={}; metas={}
                for view,targets in (('all_36',adapter.targets),('common_11',tuple(experiments))):
                    public=public_problem(adapter,experiments,targets)
                    choices[view],metas[view]=decide(adapter.features,adapter.costs,adapter.baseline,targets,experiments,observations,public)
                # Reference material becomes accessible only after all choices have been fixed.
                reference=data['reference_normalized_return'].copy()
            means=reference.mean(axis=1); net=means-np.asarray(adapter.costs); scene={'context':context,'seed':seed,'views':{}}
            for view in VIEWS:
                targets=adapter.targets if view=='all_36' else experiments; picks=choices[view]
                oracle=float(np.max(net[list(targets)])); methods={}; pairs={}
                for name in METHODS:
                    i=picks[name]; b=adapter.baseline; value=float(net[i]-means[b])
                    radius=0. if i==b else paired_radius(reference[i],reference[b],.01/(80*2*len(METHODS)))
                    methods[name]={'selected_index':i,'untested':i not in experiments,'abstention':i==b,
                        'net_gain_reference_point':value,'gain_interval_reference_only':[value-radius,value+radius],
                        'harm':'harmful' if value+radius<0 else ('not_harmful' if value-radius>=0 else 'uncertain'),
                        'regret_reference_point':float(oracle-net[i])}
                i=picks['conditioned']
                for name in COMPARATORS:
                    j=picks[name]; difference=float(net[j]-net[i]);
                    radius=0. if i==j else paired_radius(reference[j],reference[i],.01/(80*2*len(COMPARATORS)))
                    pairs[name]={'point':difference,'reference_interval':[difference-radius,difference+radius]}
                scene['views'][view]={'methods':methods,'paired_regret_cora_minus_comparator':pairs,'decisions':metas[view]}
            rows.append(scene);print(context,seed,flush=True)
    summaries={}
    for context in protocol['seeds']:
        scenes=[r for r in rows if r['context']==context];summaries[context]={}
        for view in VIEWS:
            summaries[context][view]={}
            for name in COMPARATORS:
                values=[s['views'][view]['paired_regret_cora_minus_comparator'][name] for s in scenes]
                bounds=np.asarray([x['reference_interval'] for x in values]);
                result=paired_scene_bootstrap(bounds[:,0],bounds[:,1],family_size=8,seed=551244,repetitions=20000,
                                              alpha_scene=.04,alpha_reference=.01)
                result['point_mean']=float(np.mean([x['point'] for x in values]))
                summaries[context][view][name]=result
    result={'stage':'independent cohort, H3 assumed; no model guarantee','protocol_sha256':digest(protocol_path),
            'caveats':['Reference intervals require bounded support and i.i.d. episode keys; no formal floating-point proof.',
                       'Bootstrap is approximate and resamples territories; reference uncertainty is separately included.',
                       'Each target-view comparison family is corrected over two contexts and four baselines.',
                       'Published nontransductive OD-LinBAI and SH can only recommend the 11 measurable organizations.',
                       'No general deployment-safety or per-trajectory guarantee is claimed.',
                       'Reference max is noisy; point regret may be upward-biased. Paired regret differences cancel the oracle.'],
            'summaries':summaries,'scenes':rows}
    (output/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--protocol',required=True,type=Path);ap.add_argument('--input',required=True,type=Path);ap.add_argument('--output',required=True,type=Path)
    a=ap.parse_args();analyze(a.protocol,a.input,a.output)

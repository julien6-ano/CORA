"""Common held-out organizational compositions under restricted experiments."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import jax
import numpy as np
from cora.features import FeatureEncoder
from cora.benchmarks.native_partition import NativePartitionEnv,NativePartitionTrial
from cora.benchmarks.partition_campaign import ROOT,SOURCES
from cora.benchmarks.methods import run_method
from cora.benchmarks.problems import encode
from cora.benchmarks.coverage import json_scalar


def execute(config,output):
    config=Path(config);cfg=json.loads(config.read_text());output=Path(output)
    sources=SOURCES+['benchmarks/native_transfer.py','benchmarks/rage.py','vendor/rage_upstream.py','vendor/rage_provenance.json','vendor/RAGE_LICENSE'];content=b''.join((ROOT/'src/cora'/p).read_bytes() for p in sources)
    digest=hashlib.sha256(config.read_bytes()+content).hexdigest();output.mkdir(parents=True,exist_ok=True)
    manifest=output/'manifest.json';expected=len(cfg['contexts'])*len(cfg['seeds'])*len(cfg['methods'])*len(cfg['budgets'])
    if manifest.exists() and json.loads(manifest.read_text())['fingerprint']!=digest:raise ValueError('Source/config changed: use a new folder')
    if not manifest.exists() and any(output.iterdir()):raise ValueError('Unrecognized output folder')
    manifest.write_text(json.dumps({'fingerprint':digest,'config':cfg,'expected_rows':expected,'training_steps':0},indent=2)+'\n')
    provenance=output/'provenance'
    if not provenance.exists():
        provenance.mkdir();shutil.copy2(config,provenance/config.name)
        for p in sources:
            target=provenance/'src/cora'/p;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/'src/cora'/p,target)
    rows=[]
    for context in cfg['contexts']:
        env=NativePartitionEnv(context,cfg['horizon'])
        for seed in cfg['seeds']:
            folder=output/context/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True);trial=NativePartitionTrial(env,cfg,seed)
            bits=trial.public.bits
            training=np.flatnonzero((bits[:,:3].sum(1)==0)|(bits[:,3:].sum(1)==0))
            testing=np.flatnonzero((bits[:,:3].sum(1)>0)&(bits[:,3:].sum(1)>0))
            if len(training)!=11 or len(testing)!=25:raise ValueError('Unexpected canonical composition split')
            path=folder/'reference.json'
            if path.exists():values=np.asarray(json.loads(path.read_text())['values'])
            else:
                values=trial.reference();path.write_text(json.dumps({'values':values.tolist(),'costs':trial.public.costs.tolist(),
                    'bits':bits.tolist(),'training_indices':training.tolist(),'testing_indices':testing.tolist(),
                    'catalogue':trial.catalogue_metadata,'protocol':env.protocol_metadata()},indent=2)+'\n')
            net=values-trial.public.costs
            for method in cfg['methods']:
                public=trial.public
                if method=='full_monomial_active':public=replace(public,family=FeatureEncoder.from_hyperedges(6,(tuple(range(6)),)).family)
                elif method=='global_linear':public=replace(public,family=FeatureEncoder.from_hyperedges(6,tuple((i,) for i in range(6))).family)
                path=folder/f'{method}.json'
                if method=='rage_budgeted':
                    from cora.benchmarks.rage import experimental_coordinates
                    try:experimental_coordinates(encode(bits,public.family),training,np.flatnonzero(public.valid))
                    except ValueError as error:
                        saved={'status':'unsupported','reason':str(error),'experiments':[],'decisions':[]}
                        path.write_text(json.dumps(saved,indent=2)+'\n')
                        for budget in cfg['budgets']:
                            rows.append({'context':context,'seed':seed,'method':method,'budget':budget,'queries':0,'status':'unsupported','reason':str(error)})
                        continue
                if path.exists():saved=json.loads(path.read_text())
                else:
                    trial.start_method();before=trial.executed_rollouts
                    decisions,logs=run_method('cora_no_confidence' if method=='full_monomial_active' else method,public,trial.observe,cfg['budgets'],seed,
                        {'ridge':.01,'diagnostic_scale':1.,'experimental_indices':training.tolist()})
                    if any(log['index'] not in training for log in logs):raise ValueError('Held-out composition queried')
                    saved={'decisions':decisions,'experiments':logs,'computed_native_simulations':trial.executed_rollouts-before,
                           'model_family':public.family,'split_note':'same 25 unmeasured two-group organizations for every method; no confirmation or deployment queries'}
                    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(saved,indent=2,default=json_scalar)+'\n');tmp.replace(path)
                x=encode(bits,public.family);train_rank=int(np.linalg.matrix_rank(x[training]));projector=np.linalg.pinv(x[training])@x[training]
                heldout_identifiable=int(np.sum(np.linalg.norm(x[testing]-x[testing]@projector,axis=1)<1e-6))
                for decision in saved['decisions']:
                    prediction=np.asarray(decision['predictions']);selected=decision['selected_index']
                    rows.append({'context':context,'seed':seed,'method':method,'budget':decision['budget'],'queries':decision['queries'],
                                 'status':'evaluated',
                                 'fixed_holdout_rmse':float(np.sqrt(np.mean((prediction[testing]-values[testing])**2))),
                                 'regret':float(net.max()-net[selected]),'net_gain':float(net[selected]-net[0]),'selected_index':selected,
                                 'harmful':bool(net[selected]<net[0]-1e-6),'constraint_satisfied':bool(public.valid[selected]),
                                 'heldout_targets':len(testing),'heldout_identifiable_under_model':heldout_identifiable,
                                 'model_parameters':len(public.family),'training_model_rank':train_rank,'certified':False})
            print(f'Completed common holdout {context}/seed_{seed}',flush=True)
        jax.clear_caches()
    (output/'results.json').write_text(json.dumps(rows,indent=2,default=json_scalar)+'\n')
    (output/'audit.json').write_text(json.dumps({'complete':len(rows)==expected,'rows':len(rows),'expected_rows':expected,
        'unsupported_rows':sum(r['status']=='unsupported' for r in rows),
        'all_constraints_satisfied':all(r.get('constraint_satisfied',True) for r in rows),'budgets_satisfied':all(r['queries']<=r['budget'] for r in rows),'training_steps':0},indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',default='configs/native_transfer.json');p.add_argument('--output',default='outputs/native-transfer');a=p.parse_args();execute(a.config,a.output)

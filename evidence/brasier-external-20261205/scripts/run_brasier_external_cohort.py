#!/usr/bin/env python3
"""Generate sealed, independent BRASIER episode banks; do not make decisions."""
from __future__ import annotations
import argparse,hashlib,json,resource,time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from cora.reconfiguration.physical import NativeAdapter,load_brasier
from cora.reconfiguration.prospective_brasier import fixed_experiments,partition_seeds


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_numpy_integer(value):
    """Convert NumPy integer scalars when writing the manifest only."""
    if isinstance(value, np.integer): return int(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def run(protocol_path,context,seed,folder):
    p=Path(protocol_path); protocol=json.loads(p.read_text())
    if protocol['stage']!='sealed before new data' or seed not in protocol['seeds'][context]:
        raise ValueError('Territory is not registered in frozen protocol')
    out=Path(folder);out.mkdir(parents=True,exist_ok=False)
    t0=time.monotonic()
    load_brasier()
    from brasier.organization import make_evaluator
    adapter=NativeAdapter({'domain':'brasier','context':context,'controller':'scripted_fixed'},
        {'gamma':1.,'horizon':{'brasier':120},'edit_cost':.25,'chunk_steps':120},seed)
    experiments=fixed_experiments(adapter.features,adapter.baseline,list(range(36)),11)
    if len(adapter.states)!=36 or len(experiments)!=11:raise ValueError('Unexpected catalogue')
    seeds=partition_seeds(seed,context,{'calibration':1,'observations':2816,'reference':4096})
    if set(seeds['observations']) & set(seeds['reference']):raise ValueError('Episode-key collision')
    evaluator=make_evaluator(adapter.env,policy=adapter.policy,steps=120)
    arrays={'observations_indices':np.array(experiments,dtype=np.int32),
            'reference_indices':np.arange(36,dtype=np.int32)}
    for name,ids in [('observations',experiments),('reference',list(range(36)))]:
        keys=jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds[name],dtype=jnp.uint32))
        raw=evaluator(adapter.assignments[ids],keys,chunk=1,key_chunk=16)
        values=(np.asarray(raw['return'],float)-adapter.low)/(adapter.high-adapter.low)
        if values.shape!=(len(ids),len(keys)) or not np.isfinite(values).all() or np.any((values<0)|(values>1)):
            raise ValueError('Invalid support, dimensions, or finite return')
        arrays[name+'_normalized_return']=values
    archive=out/'banks.npz';np.savez_compressed(archive,**arrays)
    manifest={'status':'complete','domain':'brasier','context':context,'seed':seed,
        'protocol_sha256':digest(p),'episode_keys':seeds,'bank_sha256':digest(archive),
        'experiments':experiments,'baseline':int(adapter.baseline),
        'features':adapter.features.tolist(),'states':[list(x) for x in adapter.states],
        'costs':adapter.costs.tolist(),'targets':list(adapter.targets),'assignments':adapter.assignments.tolist(),
        'support':[adapter.low,adapter.high],'support_provenance':adapter.bound_provenance,
        'observation_physical_episodes':11*2816,'reference_physical_episodes':36*4096,
        'elapsed_seconds':time.monotonic()-t0,'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'note':'Raw banks only; decision and reference analysis performed after audit of complete sealed cohort.'}
    tmp=out/'manifest.tmp';tmp.write_text(json.dumps(manifest,indent=2,allow_nan=False,default=json_numpy_integer)+'\n');tmp.replace(out/'manifest.json')
    print(json.dumps({'context':context,'seed':seed,'elapsed':manifest['elapsed_seconds']}),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--protocol',required=True,type=Path);ap.add_argument('--context',required=True)
    ap.add_argument('--seed',type=int,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();run(a.protocol,a.context,a.seed,a.output)

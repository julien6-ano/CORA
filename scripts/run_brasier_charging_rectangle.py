#!/usr/bin/env python3
"""Frozen local development pilot: charging capacity and a 2x2 contrast.

No CORA decision is evaluated. Runtime gating uses only predeclared timing and
memory measurements; partial results survive failures or a resource stop.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import secrets
import tarfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONTEXTS = ('forecast_day', 'open_season')


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False); f.write('\n')


def ints(x):
    if type(x) is int: yield x
    elif isinstance(x, dict):
        for value in x.values(): yield from ints(value)
    elif isinstance(x, list):
        for value in x: yield from ints(value)


def prepare(folder):
    from cora.reconfiguration.prospective_brasier import partition_seeds
    folder.mkdir(parents=True, exist_ok=False)
    forbidden = set()
    paths = list((ROOT/'configs').glob('**/*.json'))
    paths += list((ROOT/'outputs/jaxnav-deep-frozen-root-20261205/configs').glob('*.json'))
    paths += list((ROOT/'outputs').glob('**/scene.json'))
    for path in paths:
        forbidden.update(ints(json.loads(path.read_text())))
    seeds = []
    while len(seeds) < 2:
        seed = secrets.randbelow(2**31-1)+1
        if seed not in forbidden: seeds.append(seed); forbidden.add(seed)
    protocol = {'status': 'pre-outcome fixed developmental pilot, no CORA decision or confirmatory inference',
      'contexts_and_seeds': dict(zip(CONTEXTS,seeds)),
      'episodes': {c: partition_seeds(s,c,{'calibration':1,'observations':256,'reference':256}) for c,s in zip(CONTEXTS,seeds)},
      'catalogue_size':36,'rectangle_local_states':[[0,0],[0,1],[1,0],[1,1]],
      'rectangle_contrast_signs':[1,-1,-1,1], 'capacities':[4,1], 'banks':['observations','reference'],
      'horizon':120,'key_chunk':16,'alpha_total':.05,'family_size':8,
      'interval':'two-sided empirical Bernstein on paired 4-term normalized contrast; support [-2,2], range 4; union across 2 contexts x 2 capacities x 2 banks',
      'resource_gate':{'max_estimated_wall_seconds':1800,'margin':1.5,'max_peak_rss_kib':2097152,
                       'timing_only':True,'require_two_chunks':True},
      'pairing':'same scene, rectangle and episode keys across capacities; observation and reference keys disjoint',
      'scope':'one new territory per context; fixed 4 organizations, descriptive rates; no H3 calibration or final evaluation'}
    write(folder/'protocol.json',protocol)
    archive=folder/'snapshot.tar.gz'
    items=['src/cora','third_party/brasier','third_party/JaxMARL/jaxmarl',
           'scripts/run_brasier_charging_rectangle.py','pyproject.toml','requirements-lock.txt']
    def keep(info):return None if any(x in ('.git','__pycache__','.pytest_cache') for x in Path(info.name).parts) or info.name.endswith('.pyc') else info
    with tarfile.open(archive,'w:gz') as tar:
        for item in items: tar.add(ROOT/item,arcname=item,filter=keep)
    with tarfile.open(archive,'r:gz') as tar:
        source={x.name:hashlib.sha256(tar.extractfile(x).read()).hexdigest() for x in tar.getmembers() if x.isfile()}
    write(folder/'seal.json',{'protocol_sha256':sha(folder/'protocol.json'),'snapshot_sha256':sha(archive),'file_sha256':source})
    snap=folder/'snapshot';snap.mkdir()
    with tarfile.open(archive,'r:gz') as tar:tar.extractall(snap,filter='data')
    print(json.dumps({'snapshot_sha256':sha(archive),'seeds':protocol['contexts_and_seeds']}),flush=True)


def build_rollout(env, policy, steps):
    import jax
    import jax.numpy as jnp
    def episode(assignment,key):
        reset,continuation=jax.random.split(key)
        _,state=env.reset(reset)
        _,state=env.reassign(state,assignment[:env.config.n_drones],assignment[env.config.n_drones:])
        carry=policy.init(state); _,key=jax.random.split(continuation)
        def body(acc,k):
            state,carry,total,counts=acc
            ka,ks=jax.random.split(k);actions,next_carry=policy(ka,state,carry)
            eligible,served,denied=env.allocation(state,actions)
            _,nxt,reward,_,_=env.step_env(ks,state,actions)
            active=~state.done
            counts=counts+jnp.where(active,jnp.array([eligible.sum(),served.sum(),denied.sum(),1]),jnp.zeros(4,jnp.int32))
            total=total+jnp.where(active,reward[env.agents[0]],0.)
            nxt=jax.tree.map(lambda a,b:jnp.where(state.done,a,b),state,nxt)
            return (nxt,next_carry,total,counts),None
        init=(state,carry,jnp.zeros(()),jnp.zeros(4,jnp.int32))
        (last,_,total,counts),_=jax.lax.scan(body,init,jax.random.split(key,steps))
        return total,counts,last.drone_energy,last.stats[3]
    return jax.jit(jax.vmap(jax.vmap(episode,(None,0)),(0,None)))


def interval(values,delta):
    v=np.asarray(values,float)
    if not np.isscalar(delta) or isinstance(delta,(bool,np.bool_)) or not np.isfinite(delta) or not 0<delta<1:
        raise ValueError('delta must be a probability in (0,1)')
    if v.ndim!=1 or len(v)<2 or not np.isfinite(v).all() or np.any((v < -2-1e-8)|(v>2+1e-8)):
        raise ValueError('Contrast must be finite in [-2,2]')
    term=math.log(4/delta); variance=float(np.var(v,ddof=1)); mean=float(v.mean()); n=len(v)
    rad=math.sqrt(2*variance*term/n)+7*4*term/(3*(n-1))
    lower=max(-2.,mean-rad);upper=min(2.,mean+rad)
    return {'mean':mean,'variance':variance,'radius_unclipped':rad,'lower':lower,'upper':upper,
            'classification':'positive' if lower>0 else ('negative' if upper<0 else 'indeterminate')}


def run(folder):
    import jax
    import jax.numpy as jnp
    from brasier.policies import ScriptedTeam
    from brasier.organization import make_evaluator
    from cora.reconfiguration.brasier_charging import CapacityLimitedCharging
    from cora.reconfiguration.physical import NativeAdapter
    seal=json.loads((folder/'seal.json').read_text());proto=json.loads((folder/'protocol.json').read_text())
    if sha(folder/'protocol.json')!=seal['protocol_sha256'] or sha(folder/'snapshot.tar.gz')!=seal['snapshot_sha256']:raise ValueError('Seal mismatch')
    for path,digest in seal['file_sha256'].items():
        if sha(ROOT/path)!=digest:raise ValueError('Snapshot source mismatch: '+path)
    out=folder/'results';out.mkdir(exist_ok=False)
    write(out/'runtime.json',{'jax':jax.__version__,'numpy':np.__version__,'python':os.sys.version,'seal_sha256':sha(folder/'seal.json')})
    timing=None
    for context,seed in proto['contexts_and_seeds'].items():
        profile={'domain':'brasier','context':context,'controller':'scripted_fixed'}
        cfg={'gamma':1.,'horizon':{'brasier':120},'edit_cost':.25,'chunk_steps':120}
        adapter=NativeAdapter(profile,cfg,seed)
        lookup={tuple(s):i for i,s in enumerate(adapter.states)}
        ids=[lookup[tuple(s)] for s in proto['rectangle_local_states']]
        if len(lookup)!=36 or len(set(ids))!=4:raise ValueError('Fixed catalogue/rectangle mismatch')
        assignments=adapter.assignments[ids]
        for slots in proto['capacities']:
            env=CapacityLimitedCharging(adapter.env,slots);policy=ScriptedTeam(env);fn=build_rollout(env,policy,120)
            for bank in proto['banks']:
                keys=proto['episodes'][context][bank]; chunks=[];start=time.monotonic()
                for k in range(0,len(keys),proto['key_chunk']):
                    subset=keys[k:k+proto['key_chunk']]; key_arrays=jax.vmap(jax.random.PRNGKey)(jnp.asarray(subset,dtype=jnp.uint32))
                    t=time.monotonic();result=jax.tree.map(np.asarray,fn(jnp.asarray(assignments),key_arrays));elapsed=time.monotonic()-t
                    chunks.append(result)
                    if timing is None and k==0: first=elapsed
                    if timing is None and k==proto['key_chunk']:
                        # 128 chunks total, four separate env compilations,
                        # independent evaluator checks, setup and margin.
                        projected=1.5*(4*first+128*elapsed+8*30+60)
                        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                        timing={'first_chunk_seconds':first,'warmed_chunk_seconds':elapsed,'projected_wall_seconds':projected,'max_rss_kib':rss}
                        if projected>proto['resource_gate']['max_estimated_wall_seconds'] or rss>proto['resource_gate']['max_peak_rss_kib']:
                            np.savez_compressed(out/'resource_gate_partial.npz', returns=np.concatenate([q[0] for q in chunks],axis=1),
                                                counts=np.concatenate([q[1] for q in chunks],axis=1))
                            write(out/'resource_gate_stop.json',timing);print('Stopped by frozen timing/memory gate',flush=True);return
                        write(out/'resource_gate_pass.json',timing)
                ret=np.concatenate([q[0] for q in chunks],axis=1);counts=np.concatenate([q[1] for q in chunks],axis=1)
                energy=np.concatenate([q[2] for q in chunks],axis=1);crashes=np.concatenate([q[3] for q in chunks],axis=1)
                name=f'{context}-slots{slots}-{bank}';np.savez_compressed(out/(name+'.npz'),returns=ret,counts=counts,energy=energy,crashes=crashes,keys=np.asarray(keys,dtype=np.uint32))
                if ret.shape!=(4,256) or not np.isfinite(ret).all() or np.any(ret<adapter.low-1e-6) or np.any(ret>adapter.high+1e-6):raise ValueError('Return support or shape mismatch')
                if np.any(counts[:,:,0]!=counts[:,:,1]+counts[:,:,2]):raise ValueError('Request count mismatch')
                normal=(ret-adapter.low)/(adapter.high-adapter.low)
                contrast=np.asarray(proto['rectangle_contrast_signs'])@normal
                band=interval(contrast,proto['alpha_total']/proto['family_size'])
                # Independently recompute the first reference through the
                # uninstrumented evaluator, with the exact same key and org.
                evaluator=make_evaluator(env,policy=policy,steps=120)
                uninstrumented=evaluator(assignments[:1],jnp.stack([jax.random.PRNGKey(keys[0])]),chunk=1,key_chunk=1)['return'][0,0]
                drift=abs(float(uninstrumented)-float(ret[0,0]))
                if drift>1e-5:
                    write(out/(name+'-evaluator-error.json'),{'instrumented_return':float(ret[0,0]),'native_return':float(uninstrumented),'difference':drift})
                    raise ValueError('Instrumented return differs from native evaluator')
                req=int(counts[:,:,0].sum());den=int(counts[:,:,2].sum())
                write(out/(name+'.json'),{'context':context,'seed':seed,'slots':slots,'bank':bank,'ids':ids,
                    'states':proto['rectangle_local_states'],'catalogue_sha256':hashlib.sha256(np.asarray(adapter.assignments).tobytes()).hexdigest(),
                    'raw_array_sha256':sha(out/(name+'.npz')),'eligible_requests':req,'denied_requests':den,
                    'denied_per_eligible':den/req if req else None,'episodes_with_denied':int(np.sum(np.any(counts[:,:,2]>0,axis=0))),
                    'episodes_with_denied_unit':'episode key, aggregated over four organizations',
                    'crashes_total':int(crashes.sum()),'end_energy_mean':float(energy.mean()),
                    'interaction_normalized':band,'per_contrast_alpha':proto['alpha_total']/proto['family_size'],
                    'return_support_raw':[adapter.low,adapter.high],'uninstrumented_return_abs_difference':drift,
                    'wall_seconds':time.monotonic()-start,'adapter_provenance':env.provenance()})
                print('Completed '+name,flush=True)
    write(out/'complete.json',{'status':'complete','result_sha256':{p.name:sha(p) for p in out.glob('*') if p.is_file()}})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run']);p.add_argument('--folder',required=True,type=Path);a=p.parse_args()
    (prepare if a.action=='prepare' else run)(a.folder.resolve())

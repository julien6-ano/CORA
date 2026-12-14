#!/usr/bin/env python3
"""Physically execute each frozen design's deterministic JaxNav probe calls.

Every plan/access pair runs all of its own 12 episodes. A repeated organization
is executed again with the same deterministic initial state and key. These are
repeat calls, not independent samples. Full-catalogue references are generated
separately by the campaign runner and are not read here.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from cora.constrained.native import ConstrainedJaxNav
from generate_icaps_conditioned_values import traced_simulator

METHODS=('rank_repeat','breadth','decision')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',required=True,type=Path)
    p.add_argument('--seed',required=True,type=int)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    if args.output.exists():raise ValueError('Refusing to overwrite an existing probe archive')
    cfg=json.loads(args.protocol.read_text())
    simulate=traced_simulator()
    arrays={}
    for context in ('isolated','shared'):
        start=time.monotonic()
        env=ConstrainedJaxNav(2,context,cfg['horizon'])
        states=env.constraints.enumerate()
        base=env.level(args.seed)
        policy=env.policy(base,'current')
        key=jax.random.fold_in(jax.random.PRNGKey(args.seed),0)
        if policy.exploration != 0:
            raise ValueError('Frozen deterministic policy required')
        for access in ('full','restricted'):
            plan=cfg['plans'][f'jaxnav/{context}/{access}']
            if [list(s) for s in states] != plan['states']:
                raise ValueError('Native catalogue differs from frozen plan')
            for method in METHODS:
                counts=np.asarray(plan['plan'][method],dtype=int)
                indices=np.repeat(np.arange(len(states)),counts)
                if len(indices)!=12:raise ValueError('Expected exactly 12 physical calls per method')
                values=[]
                for begin in range(0,len(indices),4):
                    ids=indices[begin:begin+4]
                    opts=[env.organization_state(base,states[int(i)]) for i in ids]
                    stack=jax.tree.map(lambda *xs:jnp.stack(xs),*opts)
                    keys=jnp.repeat(key[None],len(ids),axis=0)
                    streams=jnp.zeros(len(ids),dtype=jnp.uint32)
                    result=simulate(env,policy,stack,keys,streams,cfg['horizon'],cfg['jaxnav_gamma'])
                    values.extend(np.asarray(result['return'],dtype=float).tolist())
                prefix=f'{context}__{access}__{method}'
                arrays[prefix+'__indices']=indices.astype(np.int32)
                arrays[prefix+'__returns']=np.asarray(values)
        print(json.dumps({'context':context,'seed':args.seed,'rollouts':72,'wall_seconds':time.monotonic()-start}),flush=True)
        jax.clear_caches()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('xb') as f:np.savez_compressed(f,**arrays)

if __name__=='__main__':main()

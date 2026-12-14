#!/usr/bin/env python3
"""Independent development-only BRASIER precision pilot with durable prefixes.

Each process evaluates two independent, common-random-number banks. Prefixes
are fixed before seeing outcomes and retained even when a later block fails.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path
import numpy as np
from cora.reconfiguration.paired_concentration import paired_intervals
from cora.reconfiguration.physical import NativeAdapter, load_brasier
from cora.reconfiguration.prospective_brasier import fixed_experiments, partition_seeds

PREFIXES = (256, 1024, 4096)
CONTEXTS = ('forecast_day', 'open_season')
SEEDS = {'forecast_day': (68751000, 68751001, 68751002, 68751003),
         'open_season': (68751004, 68751005, 68751006, 68751007)}


def run(context, seed, directory):
    if context not in CONTEXTS or seed not in SEEDS[context]:
        raise ValueError('Territory is not part of the pre-fixed pilot')
    import jax
    import jax.numpy as jnp
    load_brasier()
    from brasier.organization import make_evaluator
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    counts = {'calibration': 1, 'observations': PREFIXES[-1], 'reference': PREFIXES[-1]}
    seeds = partition_seeds(seed, context, counts)
    profile = {'domain': 'brasier', 'context': context, 'controller': 'scripted_fixed'}
    config = {'gamma': 1., 'horizon': {'brasier': 120}, 'edit_cost': .25, 'chunk_steps': 120}
    adapter = NativeAdapter(profile, config, seed)
    experiments = fixed_experiments(adapter.features, adapter.baseline, list(range(len(adapter.states))), 11)
    selections = {'observations': experiments, 'reference': list(range(len(adapter.states)))}
    if len(selections['reference']) != 36:
        raise ValueError('Expected 36 organizations')
    evaluator = make_evaluator(adapter.env, policy=adapter.policy, steps=120)
    manifest = {'status':'running', 'context': context, 'scene_seed':seed, 'prefixes':PREFIXES,
                'purpose':'exploratory development pilot; excluded from calibration and assessment',
                'delta_per_bank_and_prefix':.05, 'horizon':120, 'experiment_ids':experiments,
                'baseline':int(adapter.baseline), 'episode_keys':seeds,
                'note':'Reference is an independent episode partition, inaccessible to selection; no claim of exact reference.',
                'python':sys.version,'jax':jax.__version__,'started_unix':time.time()}
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    banks = {'observations': [], 'reference': []}
    t0 = time.monotonic()
    previous = 0
    for n in PREFIXES:
        prefix_start = time.monotonic()
        for partition, ids in selections.items():
            keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds[partition][previous:n], dtype=jnp.uint32))
            # Technical pilot found key_chunk=16 numerically equivalent to 1
            # for the same keys; all frozen production block sizes divide 16.
            key_chunk = 16 if (n-previous) % 16 == 0 else 1
            raw = evaluator(adapter.assignments[ids], keys, chunk=1, key_chunk=key_chunk)
            value = (np.asarray(raw['return'], dtype=float)-adapter.low)/(adapter.high-adapter.low)
            if value.shape != (len(ids), n-previous) or not np.isfinite(value).all() or np.any((value < -1e-7) | (value > 1+1e-7)):
                raise ValueError('Invalid return bank or support violation')
            banks[partition].append(value)
        summaries, arrays = {}, {}
        for partition, ids in selections.items():
            value = np.concatenate(banks[partition],axis=1)
            baseline = ids.index(int(adapter.baseline))
            band = paired_intervals(value, baseline, delta=.05)
            diff = value[band['indices']] - value[baseline]
            var = diff.var(axis=1,ddof=1)
            independent = value[band['indices']].var(axis=1,ddof=1) + value[baseline].var(ddof=1)
            ratio = np.divide(var,independent,out=np.full_like(var,np.nan),where=independent>0)
            valid_ratio = ratio[np.isfinite(ratio)]
            costs = np.asarray(adapter.costs)[np.asarray(ids)[band['indices']]]
            summaries[partition] = {'contrasts':len(band['indices']),
                'paired_variance_median':float(np.median(var)),
                'variance_ratio_median':float(np.median(valid_ratio)) if len(valid_ratio) else None,
                'bernstein_radius_median':float(np.median(band['radius'])),
                'absolute_signal_median':float(np.median(np.abs(band['mean']))),
                'net_signal_median':float(np.median(band['mean']-costs)),
                'positive_net_lcb_count':int(np.sum(band['lower']-costs > 0))}
            arrays[partition+'_normalized_return']=value
            arrays[partition+'_indices']=np.asarray(ids,dtype=np.int32)
        output = directory/f'prefix-{n}.npz'
        np.savez_compressed(output, **arrays)
        report = {'n':n, 'observations':summaries['observations'],'reference':summaries['reference'],
                  'block_wall_seconds':time.monotonic()-prefix_start,
                  'total_wall_seconds':time.monotonic()-t0,
                  'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  'array_sha256':hashlib.sha256(output.read_bytes()).hexdigest()}
        (directory/f'prefix-{n}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps(report),flush=True)
        previous=n
    manifest['status']='complete'
    manifest['finished_unix']=time.time()
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--context',required=True,choices=CONTEXTS)
    p.add_argument('--seed',required=True,type=int)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();run(a.context,a.seed,a.output)

if __name__ == '__main__':
    main()

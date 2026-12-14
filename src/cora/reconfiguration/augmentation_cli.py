"""Public augmentation preview; no observations, oracle values or simulation."""
import argparse
from pathlib import Path
import numpy as np
from cora.server.storage import read_json,atomic_json,digest
from .augmentation import AugmentationProblem,augment
from .paths import Edge,shortest_plans


def design(public,**limits):
    allowed={'states','features','initial','edges','available','initial_counts','experiment_costs','noise_proxies',
             'targets','precision','structural_bound','delta','continuation_id','controller_paused_during_edits','bounds_established'}
    if set(public)-allowed:raise ValueError('Unknown/private fields in public augmentation input')
    if public.get('controller_paused_during_edits') is not True or not public.get('continuation_id'):raise ValueError('Suspended fixed continuation required')
    states=tuple(map(tuple,public['states']))
    if len(states)!=len(set(states)) or len(states)!=len(public['features']):raise ValueError('Unique admissible states matching feature rows required')
    paths=shortest_plans(len(states),[Edge(*a) for a in public['edges']],public['initial'])
    targets=tuple(public.get('targets',list(map(int,paths['reachable']))))
    if not set(targets)<=set(paths['reachable']):raise ValueError('Every decision target must be reachable')
    p=AugmentationProblem(public['features'],tuple(public['available']),targets,
        np.array(public['initial_counts']),public['experiment_costs'],public['noise_proxies'],public['precision'],
        public['structural_bound'],public.get('delta',.05),public['initial'])
    return {**augment(p,**limits),'deployment_executed':False,'bounds_established':bool(public.get('bounds_established',False)),
            'continuation_id':public['continuation_id'],'reachable_targets':paths['reachable'].tolist(),
            'deployment_costs':[None if not np.isfinite(c) else float(c) for c in paths['costs']],
            'cost_semantics':'additional experimental query costs are separate from deployment path costs'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('problem');p.add_argument('--output',required=True)
    p.add_argument('--strategy',choices=('exhaustive','greedy'),default='exhaustive');p.add_argument('--max-added-queries',type=int,default=16);p.add_argument('--max-configurations',type=int,default=10000)
    a=p.parse_args();out=Path(a.output)
    if out.exists():raise ValueError('Never overwrite a prior design record')
    result=design(read_json(a.problem),strategy=a.strategy,max_added_queries=a.max_added_queries,max_configurations=a.max_configurations)
    result['public_input_sha256']=digest(a.problem);atomic_json(out,result);print(out)

if __name__=='__main__':main()

"""Plan from a compiled public catalogue and fixed-design observations."""
import argparse
from pathlib import Path
import numpy as np
from cora.server.storage import read_json,atomic_json,digest
from .paths import Edge,shortest_plans
from .certificates import certify


def plan(public):
    allowed={'role','states','features','initial','edges','experiments','means','covariance_proxy',
             'structural_bound','delta','continuation_id','controller_paused_during_edits','design_fixed_before_outcomes',
             'assumptions_established','reconstruction_strategy'}
    extra=set(public)-allowed
    if extra:raise ValueError('Unknown/private fields in public planner input: '+str(sorted(extra)))
    if public.get('controller_paused_during_edits') is not True or not public.get('continuation_id'):
        raise ValueError('Terminal-entity planning requires suspended continuation and a declared context/policy identity')
    states=tuple(map(tuple,public['states']));features=np.asarray(public['features'],float)
    if len(set(states))!=len(states) or features.ndim!=2 or len(features)!=len(states):raise ValueError('Unique already-admissible entities and matching features required')
    routes=shortest_plans(len(states),[Edge(*edge) for edge in public['edges']],public['initial'])
    result=certify(features,public['experiments'],public['means'],public['covariance_proxy'],routes['costs'],
        baseline=public['initial'],targets=routes['reachable'],structural_bound=public['structural_bound'],delta=public['delta'],
        design_fixed_before_outcomes=public.get('design_fixed_before_outcomes',False),
        assumptions_established=public.get('assumptions_established',False),
        reconstruction_strategy=public.get('reconstruction_strategy','variance'))
    proposed=result['selected_index']
    selected=proposed if public.get('assumptions_established',False) else public['initial']
    indices=routes['plans'][selected]
    return {'role':public.get('role','user_supplied_public_problem'),'continuation_id':public['continuation_id'],
        'certificate':result,'selected_plan_indices':indices,'selected_plan_entities':[list(states[i]) for i in indices],
        'proposed_plan_indices':routes['plans'][proposed],
        'deployment_authorized':bool(public.get('assumptions_established',False)),
        'plan_cost':float(routes['costs'][selected]),'unreachable_organizations':[i for i in range(len(states)) if routes['plans'][i] is None],
        'catalogue_counts':{'admissible':len(states),'reachable':len(routes['reachable']),'contrast_identifiable':result['covered_target_count']},
        'simulation_calls':0,'normative_contract':'Every supplied entity is already compiled as admissible; all plan edges are explicitly declared.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('problem');p.add_argument('--output',required=True);a=p.parse_args()
    target=Path(a.output)
    if target.exists():raise ValueError('Refuse to overwrite a prior decision record')
    result=plan(read_json(a.problem));result['public_input_sha256']=digest(Path(a.problem));atomic_json(target,result)
    print(target)

if __name__=='__main__':main()

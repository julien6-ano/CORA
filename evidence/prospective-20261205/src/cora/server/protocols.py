"""Frozen protocol definitions and oracle-separated analytic organizations."""
from dataclasses import replace
from itertools import permutations, product
import json
import re
from pathlib import Path
import numpy as np

FACTORIAL = [f'{m}__{a}' for m in ('active', 'uniform', 'rage') for a in ('audit', 'plain')] + ['no_op']
CONFIRMED = [m + '__plain' for m in ('active', 'uniform', 'rage')] + ['no_op']


def default_config():
    return {'version': 'defensibility-v1', 'horizon': 120, 'gamma': .99,
            'telemetry_noise_std': .05, 'swap_cost': .01, 'chunk_steps': 32,
            'delta': .05, 'audit_delta': .01,
            'audit_rule': 'one third of discovery; skip saturated/insufficient residual designs; calibration never reused', 'reference_repetitions': 1,
            'recording': 'all_executed_episodes_and_all_measurements',
            'profiles': [
                *[{'protocol': 'attribution', 'case': case, 'controller': 'current',
                   'seeds': list(range(32000, 32030)), 'budgets': [128, 256, 512],
                   'methods': FACTORIAL} for case in ('isolated', 'coupled', 'misspecified')],
                *[{'protocol': 'composition', 'case': f'blocks_{g}', 'blocks': g,
                   'seeds': list(range(33000, 33030)), 'budgets': [64, 128, 256],
                   'methods': ['active', 'uniform', 'rage']} for g in (2, 3, 4)],
                *[{'protocol': 'controller', 'case': case, 'agents': n, 'controller': c,
                   'geometry': geometry, 'gate_width': 1,
                   'seeds': list(range(34000, 34030)), 'budgets': [256],
                   'methods': CONFIRMED}
                  for case, n, geometry in [('narrow_passage_6', 6, 'doorway'), ('hall_12', 12, 'hall')]
                  for c in ('current', 'astar')],
            ],
            'analysis': {'bootstrap_repetitions': 10000, 'bootstrap_seed': 84101,
                'primary_budget': {'attribution': 256, 'controller': 256, 'composition': 128},
                'primary_metric': {'attribution': 'regret', 'controller': 'regret', 'composition': 'rmse'},
                'families': 'paired active-minus-uniform/RAGE per protocol at primary budget; Bonferroni seed-bootstrap intervals; other budgets exploratory',
                'aggregation': 'equal weight per declared context; resample seeds jointly across paired contexts',
                'interpretation': 'No interval containing zero establishes equivalence; no outcome-based removal.'}}


def profile_id(profile):
    return profile['protocol'] + '/' + profile['case'] + '/' + profile.get('controller', 'analytic')


def result_path(profile, seed, method, budget):
    return f"units/{profile_id(profile)}/seed_{seed}/{method}/B_{budget}/result.json"


def expected_results(config):
    return [result_path(p, s, m, b) for p in config['profiles'] for s in p['seeds']
            for m in p['methods'] for b in p['budgets']]


def historical_seeds(config_dir):
    result = set()
    def collect(value):
        if isinstance(value, dict):
            for k, v in value.items():
                if k in ('seeds', 'pilot_seeds') and isinstance(v, list):
                    result.update(x for x in v if isinstance(x, int))
                else:
                    collect(v)
        elif isinstance(value, list):
            for v in value:
                collect(v)
    for path in Path(config_dir).glob('*.json'):
        if path.name == 'defensibility.json':
            continue
        collect(json.loads(path.read_text()))
    return result


def validate_config(config, existing=()):
    if config['version'] != 'defensibility-v1' or config['recording'] != 'all_executed_episodes_and_all_measurements':
        raise ValueError('Unsupported protocol/recording version')
    ids = [profile_id(p) for p in config['profiles']]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Unique nonempty profiles required')
    seen = {}
    for p in config['profiles']:
        if not re.fullmatch(r'[A-Za-z0-9_-]+',p['case']) or not re.fullmatch(r'[A-Za-z0-9_-]+',p.get('controller','analytic')):
            raise ValueError('Profile names must be portable identifiers')
        if p['protocol'] not in ('attribution', 'composition', 'controller'):
            raise ValueError('Unknown protocol')
        if p['protocol']=='composition' and (p.get('blocks') not in (2,3,4) or p['case']!=f"blocks_{p.get('blocks')}"):
            raise ValueError('Composition profiles require two, three or four blocks')
        if p['protocol']=='attribution' and p['case'] not in ('isolated','coupled','misspecified'):
            raise ValueError('Unknown attribution context')
        if p['protocol']=='controller' and (p.get('controller') not in ('current','astar') or p.get('agents') not in (6,12) or p.get('geometry') not in ('hall','doorway')):
            raise ValueError('Unknown controller profile')
        if not p['seeds'] or len(set(p['seeds'])) != len(p['seeds']) or any(not isinstance(s, int) or s < 0 or s >= 2**32 for s in p['seeds']):
            raise ValueError('Unique uint32 seeds required')
        if set(p['seeds']) & set(existing):
            raise ValueError('Seeds overlap a historical campaign')
        if not p['budgets'] or any(not isinstance(b, int) or b < 8 for b in p['budgets']) or len(set(p['budgets'])) != len(p['budgets']):
            raise ValueError('Unique budgets >=8 required')
        if config['analysis']['primary_budget'][p['protocol']] not in p['budgets']:
            raise ValueError('Primary analysis budget must be included')
        expected = {'composition': {'active', 'uniform', 'rage'},
                    'attribution': set(FACTORIAL), 'controller': set(CONFIRMED)}[p['protocol']]
        if not p['methods'] or not set(p['methods']) <= expected or len(set(p['methods'])) != len(p['methods']):
            raise ValueError('Invalid discovery methods')
        previous = seen.setdefault(p['protocol'], set())
        previous.update(p['seeds'])
    names = list(seen)
    if any(seen[a] & seen[b] for i, a in enumerate(names) for b in names[i+1:]):
        raise ValueError('Protocol assessment seeds must be disjoint')
    if not isinstance(config['reference_repetitions'],int) or config['reference_repetitions']<1:
        raise ValueError('Positive reference repetition count required')
    if config['horizon'] < 1 or config['chunk_steps'] < 1 or not 0 < config['gamma'] <= 1:
        raise ValueError('Invalid simulation duration')
    if config['telemetry_noise_std'] < 0 or config['swap_cost'] < 0:
        raise ValueError('Nonnegative noise and costs required')
    if not 0 < config['delta'] < 1 or not 0 < config['audit_delta'] < 1:
        raise ValueError('Invalid error allocation')


class CompositionTrial:
    """No simulator: hidden local value tables, same accessible anchors for all."""
    def __init__(self, groups, seed, config):
        from cora.benchmarks.problems import PublicProblem
        from cora.organization_value_space import OrganizationValueSpace
        levels = list(permutations(range(3)))
        choices = list(product(range(6), repeat=groups))
        self.assignments = np.array([sum((tuple(3*g+x for x in levels[j]) for g,j in enumerate(row)), ()) for row in choices])
        space = OrganizationValueSpace.from_assignments(self.assignments, tuple(tuple(range(3*g,3*g+3)) for g in range(groups)))
        self.space = space
        rng = np.random.default_rng(np.random.SeedSequence([seed, 661]))
        tables = rng.normal(size=(groups, 6))
        self.values = np.array([sum(tables[g, j] for g, j in enumerate(row)) for row in choices])
        def swaps(p):
            seen = set();cycles = 0
            for i in range(3):
                if i not in seen:
                    cycles += 1;j=i
                    while j not in seen:
                        seen.add(j);j=p[j]
            return 3-cycles
        local_costs = np.array([swaps(p) for p in levels])
        costs = config['swap_cost'] * np.array([sum(local_costs[j] for j in row) for row in choices])
        bits = ((np.arange(len(choices))[:, None] >> np.arange(max(1, (len(choices)-1).bit_length()))) & 1).astype(int)
        self.public = PublicProblem(f'composition_{groups}', bits, costs, np.ones(len(bits),bool), ((),),
                                    config['telemetry_noise_std'], 'analytic-fixed-continuation-v1', space.features, 'semantic_block_states', space.construction_metadata())
        self.experiments = np.array(space.anchors)
        self.targets = np.array([i for i in range(len(bits)) if i not in set(self.experiments)])
        self.metadata = {'organizations': len(bits), 'dimensions': space.dimension,
                         'anchors': list(space.anchors), 'heldout': self.targets.tolist(),
                         'catalogue_encoding': 'binary row index, not elementary edit bits',
                         'known_assumptions': 'rectangular admissibility; independent additive block values; arbitrary within-block permutation values'}


def make_native(profile, config):
    if profile['protocol'] == 'attribution':
        from cora.benchmarks.native_partition import NativePartitionEnv
        return NativePartitionEnv(profile['case'], config['horizon'])
    from cora.benchmarks.native_shared import NativeSharedEnv
    return NativeSharedEnv({'id': profile['case'], 'geometry': profile['geometry'],
                            'agents': profile['agents'], 'gate_width': profile.get('gate_width',1),
                            'model': 'full'}, config['horizon'])


def native_trial(env, profile, config, seed):
    from cora.organization_value_space import OrganizationValueSpace
    if profile['protocol'] == 'attribution':
        from cora.benchmarks.native_partition import NativePartitionTrial
        trial = NativePartitionTrial(env, config, seed)
    else:
        from cora.benchmarks.native_shared import NativeSharedTrial
        trial = NativeSharedTrial(env, config, seed)
        if profile['controller'] == 'astar':
            from cora.server.path_policy import astar_policy
            trial.policy = astar_policy(env, trial.policy.speed_caps, trial.base)
    assignments = np.array([s.organization.assignments for s in trial.options])
    if profile['protocol'] == 'attribution' and profile['case'] in ('isolated','misspecified'):
        space=OrganizationValueSpace.from_assignments(assignments, ((0,1,2),(3,4,5)))
        design = space.features
        metadata=space.construction_metadata()
        kind = 'semantic_block_states'
    else:
        design = np.eye(len(assignments));kind = 'saturated_organizations'
        metadata={'construction':'identity','organizations':len(assignments)}
    trial.public = replace(trial.public, design=design, feature_kind=kind,
                           feature_metadata=metadata,policy_version=trial.policy.version)
    return trial


def planned_contrasts(config):
    result=[]
    for p in config['profiles']:
        budget=config['analysis']['primary_budget'][p['protocol']]
        for method in p['methods']:
            if not method.startswith('active'):
                continue
            for prefix in ('uniform','rage'):
                control=method.replace('active',prefix,1)
                if control in p['methods']:
                    result.append({'protocol':p['protocol'],'case':p['case'],
                        'controller':p.get('controller','analytic'),'method':method,'control':control,
                        'budget':budget,'metric':config['analysis']['primary_metric'][p['protocol']]})
        if p['protocol']=='attribution':
            for discovery in ('active','uniform','rage'):
                method=discovery+'__audit';control=discovery+'__plain'
                if method in p['methods'] and control in p['methods']:
                    result.append({'protocol':p['protocol'],'case':p['case'],
                        'controller':p.get('controller','analytic'),'method':method,'control':control,
                        'budget':budget,'metric':config['analysis']['primary_metric'][p['protocol']]})
    return result

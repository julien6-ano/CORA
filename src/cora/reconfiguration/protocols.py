"""Prospective augmentation-v1; all scientific choices frozen before final data."""
from itertools import product
import copy
import numpy as np

VERSION='augmentation-v1'
METHODS=['box_greedy','uniform_bias','uniform_variance','uniform_direct','rage_bias','no_op']


def default_config():
    profiles=[{'protocol':'augmentation','domain':'analytic','context':c,'case':'analytic_'+c,'controller':'fixed',
               'seeds':list(range(73000,73030)),'methods':METHODS,'budgets':[128,256,512,1024]} for c in ('additive','pair_interaction','restricted')]
    profiles += [{'protocol':'augmentation','domain':'brasier','context':c,'case':'brasier_'+c,'controller':'scripted',
                  'seeds':list(range(72000,72030)),'methods':METHODS,'budgets':[128,256,512,1024]} for c in ('forecast_day','open_season')]
    profiles += [{'protocol':'augmentation','domain':'jaxnav','context':c,'case':'jaxnav_'+c,'controller':controller,
                  'seeds':list(range(72000,72030)),'methods':METHODS,'budgets':[128,256,512,1024]} for c,controller in product(('isolated','shared'),('current','astar'))]
    return {'version':VERSION,'profiles':profiles,'horizon':{'brasier':250,'jaxnav':120},'gamma':.99,'edit_cost':.01,'chunk_steps':16,
        'delta':.05,'precision':.2,'assumed_structural_bound':.02,'reference_repetitions':512,
        'design_max_expansions':12,'recording':'all_executed_episodes_and_all_measurements',
        'stages':{'development_core_hours':64,'pilot_core_hours':64,'final_core_hours':384,'total_core_hours':512},
        'analysis':{'primary_budget':512,'primary_metric':'post_confirmation_regret','bootstrap_seed':73991,'bootstrap_repetitions':10000,
                    'contrasts':[['box_greedy','uniform_bias'],['uniform_bias','uniform_variance'],['uniform_bias','uniform_direct'],['box_greedy','rage_bias']],
                    'families':'four contrasts within each context/controller at B512; Bonferroni percentile bootstrap; descriptive elsewhere',
                    'unit':'independent instance seed; never physical episode or budget row',
                    'aggregation':'equal context weights, paired instance seeds; incomplete families explicit; no equivalence from zero inclusion'},
        'confirmation':'half budget, fresh independent episodes; fixed candidate and bounded-return Hoeffding; no reuse for proposal',
        'gate_policy':'final requires external substantive priority review, matching pilot, technical tests and source/config fingerprint'}


def profile_id(p):return '/'.join((p['protocol'],p['case'],p['controller']))
def result_path(p,seed,method,budget):return f'units/{profile_id(p)}/seed_{seed}/{method}/B_{budget}/result.json'
def expected_results(c):return [result_path(p,s,m,b) for p in c['profiles'] for s in p['seeds'] for b in p['budgets'] for m in p['methods']]
def work_items(c):return [(i,p['seeds'][j]) for j in range(max(len(p['seeds']) for p in c['profiles'])) for i,p in enumerate(c['profiles']) if j<len(p['seeds'])]


def validate_config(c):
    import re
    if c['version']!=VERSION or c['recording']!='all_executed_episodes_and_all_measurements':raise ValueError('Unsupported augmentation protocol')
    if c['stages']!={'development_core_hours':64,'pilot_core_hours':64,'final_core_hours':384,'total_core_hours':512}:raise ValueError('Preserve shared 512 core-hour cap')
    if not 0<c['gamma']<=1 or not 0<c['delta']<1 or c['edit_cost']<0 or c['precision']<0 or c['assumed_structural_bound']<0:raise ValueError('Invalid scientific bounds')
    for k in ('chunk_steps','reference_repetitions','design_max_expansions'):
        if type(c[k]) is not int or c[k]<1:raise ValueError('Positive integer '+k+' required')
    if any(type(v) is not int or v<1 for v in c['horizon'].values()):raise ValueError('Positive horizons required')
    if not c['profiles'] or len(set(profile_id(p) for p in c['profiles']))!=len(c['profiles']):raise ValueError('Unique profiles required')
    for p in c['profiles']:
        if any(not re.fullmatch('[A-Za-z0-9_-]+',str(v)) for v in (p['case'],p['controller'])):raise ValueError('Portable profile identifier required')
        if p['domain'] not in ('analytic','jaxnav','brasier') or p['protocol']!='augmentation':raise ValueError('Unsupported domain')
        valid_context={'analytic':('additive','pair_interaction','restricted'),'jaxnav':('isolated','shared'),'brasier':('forecast_day','open_season')}
        if p['context'] not in valid_context[p['domain']]:raise ValueError('Unsupported context')
        if p['controller'] not in {'analytic':('fixed',),'jaxnav':('current','astar'),'brasier':('scripted',)}[p['domain']]:raise ValueError('Unsupported fixed controller')
        if not p['methods'] or len(set(p['methods']))!=len(p['methods']) or not set(p['methods'])<=set(METHODS):raise ValueError('Unsupported methods')
        if not p['seeds'] or len(set(p['seeds']))!=len(p['seeds']) or any(type(s) is not int or not 0<=s<2**32 for s in p['seeds']):raise ValueError('Unique uint32 scene seeds required')
        if not p['budgets'] or len(set(p['budgets']))!=len(p['budgets']) or c['analysis']['primary_budget'] not in p['budgets'] or any(type(b) is not int or b<8 for b in p['budgets']):raise ValueError('Budget and primary endpoint mismatch')
    analytic={s for p in c['profiles'] if p['domain']=='analytic' for s in p['seeds']}
    physical={s for p in c['profiles'] if p['domain']!='analytic' for s in p['seeds']}
    if analytic&physical:raise ValueError('Analytic and physical instance cohorts overlap')


def staged(config,stage):
    c=copy.deepcopy(config)
    if stage not in ('development','pilot','final'):raise ValueError('Unknown stage')
    if stage!='final':
        c['pilot_target_config']=copy.deepcopy(config);c['analysis']['primary_budget']=8
        c['reference_repetitions']=1;c['design_max_expansions']=2
        c['horizon']={'brasier':8,'jaxnav':8}
        for i,p in enumerate(c['profiles']):p.update(seeds=[(71000 if stage=='pilot' else 70000)+i],budgets=[8])
    c['stage']=stage;c['assessment_role']='independent_assessment' if stage=='final' else 'technical_resource_pilot_not_scientific_results'
    validate_config(c);return c


def resource_counts(c):
    queries=episodes=0;files=0
    for p in c['profiles']:
        n=len(p['seeds']);k=7 if p['domain']=='analytic' else 36
        q=n*sum(b for b in p['budgets'])*sum(m!='no_op' for m in p['methods']);queries+=q
        e=0 if p['domain']=='analytic' else q+n*k*c['reference_repetitions']
        episodes+=e;h=c['horizon'].get(p['domain'],1);files+=e*(12+(h+c['chunk_steps']-1)//c['chunk_steps'])
    return {'logical_query_ceiling':queries,'physical_episode_ceiling':episodes,'file_ceiling':files,
            'profile_instance_units':sum(len(p['seeds']) for p in c['profiles']),
            'note':'conservative 36 native organizations; references counted separately; no episode reuse assumed; paired contexts/controllers are not additional independent seeds'}

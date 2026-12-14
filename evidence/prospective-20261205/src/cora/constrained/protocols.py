"""Versioned prospective protocols. No result-dependent configuration edits."""
from itertools import product
from pathlib import Path
import json
import numpy as np
from .constraints import Factor,FactorCatalogue
from .features import BlockFeatures
from .identifiability import diagnose

METHODS=['active_local','uniform_local','rage_local','active_fixed','active_saturated','active_quotient_off']


def default_config():
    profiles=[]
    for g in (2,3,4):
        for case in ('rectangular','missing_anchors','disconnected','restricted_pool'):
            profiles.append({'protocol':'identifiability','case':f'{case}_{g}','topology':case,'blocks':g,
                             'controller':'analytic','seeds':list(range(52000,52030)),
                             'methods':['active','uniform','rage'],'budgets':[128,256,512,1024]})
    for case in ('correct','one_pair','two_pairs','higher_order'):
        profiles.append({'protocol':'enrichment','case':case,'blocks':4,'controller':'analytic',
                         'seeds':list(range(53000,53030)),'methods':METHODS,'budgets':[128,256,512,1024]})
    for g in (4,8,12):
        profiles.append({'protocol':'implicit','case':f'chain_{g}','blocks':g,'controller':'analytic',
                         'seeds':list(range(54000,54030)),'methods':['exact_oracle'],'budgets':[0]})
    for g,scene,c in product((2,3,4),('isolated','shared'),('current','astar')):
        profiles.append({'protocol':'physical','case':f'{scene}_{3*g}','scene':scene,'blocks':g,'controller':c,
                         'seeds':list(range(55000,55030)),'methods':METHODS+['no_op'],'budgets':[128,256,512,1024]})
    return {'version':'constrained-v2','horizon':120,'gamma':.99,'telemetry_noise_std':.05,'swap_cost':.01,
            'chunk_steps':32,'max_width':4,'max_clique_entries':2000000,'max_pairs':2,
            'profiles':profiles,'recording':'all_executed_episodes_and_all_measurements',
            'stages':{'development_core_hours':64,'pilot_core_hours':64,'final_core_hours':384,'total_core_hours':512},
            'analysis':{'bootstrap_repetitions':10000,'bootstrap_seed':56301,
                        'primary_budget':{'identifiability':256,'enrichment':512,'physical':512,'implicit':0},
                        'primary_metric':{'identifiability':'heldout_rmse','enrichment':'regret','physical':'regret','implicit':'elapsed_seconds'},
                        'families':'per study; paired seed bootstrap; Bonferroni across frozen contrasts; no equivalence from zero inclusion',
                        'aggregation':'equal context weights; pair seeds within study; never treat budget rows as independent'},
            'gate_policy':'final requires substantive-priority-review and technical validation; no favorable outcome required'}


def profile_id(p):return '/'.join((p['protocol'],p['case'],p['controller']))
def result_path(p,seed,method,budget):return f'\u0075nits/{profile_id(p)}/seed_{seed}/{method}/B_{budget}/result.json'
def expected_results(c):return [result_path(p,s,m,b) for p in c['profiles'] for s in p['seeds'] for b in p['budgets'] for m in p['methods']]


def work_items(config):
    # All methods/budgets of a context-seed are a work item. Rotate contexts
    # before advancing seeds, independent of any observed outcome.
    return [(i,p['seeds'][j]) for j in range(max(len(p['seeds']) for p in config['profiles'])) for i,p in enumerate(config['profiles']) if j<len(p['seeds'])]


def validate_config(c):
    if c['version']!='constrained-v2' or c['recording']!='all_executed_episodes_and_all_measurements':raise ValueError('Unsupported protocol')
    if c['stages']!={'development_core_hours':64,'pilot_core_hours':64,'final_core_hours':384,'total_core_hours':512}:raise ValueError('512 core-hour stage caps must be preserved')
    if c['horizon']<1 or c['chunk_steps']<1 or not 0<c['gamma']<=1 or c['telemetry_noise_std']<=0 or c['swap_cost']<0:raise ValueError('Positive horizon/chunks/noise and valid discount/cost required')
    if (c['max_width'],c['max_clique_entries'],c['max_pairs'])!=(4,2000000,2):raise ValueError('Changing frozen solver limits requires a new protocol version')
    import re
    for p in c['profiles']:
        if any(not re.fullmatch(r'[A-Za-z0-9_-]+',str(v)) for v in (p['protocol'],p['case'],p['controller'],*p['methods'])):raise ValueError('Portable identifiers required')
    names=[profile_id(p) for p in c['profiles']]
    if len(set(names))!=len(names) or not names:raise ValueError('Unique profiles required')
    seeds={}
    for p in c['profiles']:
        if p['protocol'] not in ('identifiability','enrichment','implicit','physical'):raise ValueError('Unknown study')
        if not p['seeds'] or len(set(p['seeds']))!=len(p['seeds']) or any(type(s) is not int or not 0<=s<2**32 for s in p['seeds']):raise ValueError('Unique uint32 seeds required')
        seeds.setdefault(p['protocol'],set()).update(p['seeds'])
        if p['blocks'] not in ((4,8,12) if p['protocol']=='implicit' else (2,3,4)):raise ValueError('Unsupported blocks')
        if not p['methods'] or len(set(p['methods']))!=len(p['methods']):raise ValueError('Unique methods required')
        allowed={'identifiability':{'active','uniform','rage'},'implicit':{'exact_oracle'},'enrichment':set(METHODS),'physical':set(METHODS+['no_op'])}[p['protocol']]
        if not set(p['methods'])<=allowed:raise ValueError('Unsupported method for study')
        if p['protocol']=='physical':
            if p['controller'] not in ('current','astar') or p['scene'] not in ('isolated','shared'):raise ValueError('Unsupported physical scene/controller')
        elif p['controller']!='analytic':raise ValueError('Analytic controller required')
        if not p['budgets'] or len(set(p['budgets']))!=len(p['budgets']) or any(type(b) is not int or b<(0 if p['protocol']=='implicit' else 8) for b in p['budgets']):raise ValueError('Invalid budget')
        if c['analysis']['primary_budget'][p['protocol']] not in p['budgets']:raise ValueError('Primary budget missing')
    from itertools import combinations
    if any(a&b for a,b in combinations(seeds.values(),2)):raise ValueError('Study seeds overlap')
    if len(set(expected_results(c)))!=len(expected_results(c)):raise ValueError('Duplicate tasks')


def catalogue(g,topology):
    factors=[]
    if topology=='missing_anchors':
        # Blocks 0 and 1 must either both retain or both change commitments.
        t=np.array([[0. if (a==0)==(b==0) else -np.inf for b in range(6)] for a in range(6)])
        factors.append(Factor((0,1),t))
    elif topology=='disconnected':
        t=np.array([[0. if (a<3)==(b<3) else -np.inf for b in range(6)] for a in range(6)])
        factors.append(Factor((0,1),t))
    elif topology=='chain':
        for i in range(g-1):
            t=np.zeros((6,6));t[5,5]=-np.inf;factors.append(Factor((i,i+1),t))
    elif topology not in ('rectangular','restricted_pool'):raise ValueError('Unknown constraint topology')
    return FactorCatalogue((6,)*g,factors)


class AnalyticTrial:
    """Evaluation truth is private; public metadata contains no outcomes."""
    def __init__(self,profile,config,seed):
        from cora.benchmarks.problems import PublicProblem
        self.profile=profile;self.config=config;self.seed=seed;g=profile['blocks']
        self.constraints=catalogue(g,profile.get('topology','rectangular'))
        self.states=self.constraints.enumerate();self.base=BlockFeatures((6,)*g)
        pairs={'one_pair':((0,1),),'two_pairs':((0,1),(2,3))}.get(profile['case'],())
        truth_model=BlockFeatures((6,)*g,pairs)
        rng=np.random.default_rng(np.random.SeedSequence([seed,g,571]))
        theta=rng.normal(size=truth_model.dimension)
        self.values=truth_model.matrix(self.states)@theta
        if profile['case']=='higher_order':self.values+=3*np.array([s[0]==1 and s[1]==1 and s[2]==1 for s in self.states])
        self.costs=config['swap_cost']*np.array([sum((0,1,1,2,2,1)[s] for s in row) for row in self.states])
        f=self.base.matrix(self.states);index={s:i for i,s in enumerate(self.states)}
        if profile.get('topology')=='restricted_pool':
            e=np.array([i for i,s in enumerate(self.states) if s[0]==0])
        elif profile['protocol']=='identifiability':
            # An outcome-free greedy independent design supplies an executable
            # replacement for forbidden single-block anchors; reserve other rows.
            chosen=[0];rank=1
            for i in range(1,len(f)):
                r=np.linalg.matrix_rank(f[chosen+[i]])
                if r>rank:chosen.append(i);rank=r
            e=np.array(chosen)
        else:e=np.arange(len(f))
        self.experiments=e;self.diagnostics=diagnose(f,e)
        self.targets=np.arange(len(f));self.heldout=np.array([i for i in self.targets if i not in set(e)],int)
        width=max(1,(len(f)-1).bit_length());bits=((np.arange(len(f))[:,None]>>np.arange(width))&1).astype(int)
        self.public=PublicProblem('constrained-v2',bits,self.costs,np.ones(len(f),bool),((),),config['telemetry_noise_std'],
                                  'analytic-fixed-v2',f,'nonrectangular_blocks',self.base.metadata(),tuple(e),tuple(i for i in self.targets if profile['protocol']!='identifiability' or self.diagnostics['contrast_identifiable'][i]))

    def assert_query(self,index,phase):
        if not 0<=index<len(self.states) or not self.constraints.validate(self.states[index]):raise ValueError('Forbidden organization')
        if phase not in ('confirmation','reference') and index not in self.experiments:raise ValueError('Unavailable experiment')

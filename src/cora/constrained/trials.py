"""Organization adapters and private evaluation data, never selector inputs."""
from dataclasses import replace
from itertools import combinations,product
import copy
import numpy as np
from .protocols import AnalyticTrial
from .features import BlockFeatures
from .identifiability import diagnose


def public_problem(states,features,costs,sigma,policy,experiments=None,targets=None):
    from cora.benchmarks.problems import PublicProblem
    n=len(states);width=max(1,(n-1).bit_length());bits=((np.arange(n)[:,None]>>np.arange(width))&1).astype(int)
    return PublicProblem('constrained-v2',bits,np.asarray(costs,float),np.ones(n,bool),((),),sigma,policy,
                         features.matrix(states),'nonrectangular_blocks',features.metadata(),
                         tuple(range(n)) if experiments is None else tuple(experiments),tuple(range(n)) if targets is None else tuple(targets))


class PhysicalTrial:
    native=True
    def __init__(self,profile,config,seed,env=None):
        from .native import ConstrainedJaxNav,PERMUTATIONS
        self.profile,self.config,self.seed=profile,config,seed
        self.env=env if env is not None else ConstrainedJaxNav(profile['blocks'],profile['scene'],config['horizon'])
        self.constraints=self.env.constraints;self.states=self.constraints.enumerate();self.initial=self.env.level(seed)
        self.options=[self.env.organization_state(self.initial,s) for s in self.states]
        self.policy=self.env.policy(self.initial,profile['controller']);self.base=BlockFeatures((6,)*profile['blocks'])
        def swaps(p):
            seen=set();cycles=0
            for i in range(3):
                if i not in seen:
                    cycles+=1;j=i
                    while j not in seen:seen.add(j);j=p[j]
            return 3-cycles
        costs=config['swap_cost']*np.array([sum(swaps(PERMUTATIONS[k]) for k in s) for s in self.states])
        self.public=public_problem(self.states,self.base,costs,config['telemetry_noise_std'],self.policy.version)
        self.experiments=np.arange(len(self.states));self.targets=self.experiments.copy();self.heldout=np.array([],int)
        self.diagnostics=diagnose(self.public.features,self.experiments);self.values=None

    def key(self,index,channel,step):
        import jax
        return jax.random.PRNGKey(np.random.SeedSequence([self.seed,index,channel,step]).generate_state(1)[0])

    def assert_query(self,index,phase):
        if not 0<=index<len(self.states) or not self.constraints.validate(self.states[index]):raise ValueError('Forbidden organizational experiment')
        self.env.spec.validate(self.options[index].organization)


def aliases(trial):
    """Ablation retaining syntactic aliases, their actual known edit costs.

    All descriptions are atomic; no intermediate organization is published.
    Ground truth is copied only into the private evaluator view.
    """
    from .native import PERMUTATIONS
    local=[]
    for bits in product((0,1),repeat=3):
        p=list(range(3))
        for bit,(i,j) in zip(bits,combinations(range(3),2)):
            if bit:p[i],p[j]=p[j],p[i]
        local.append((PERMUTATIONS.index(tuple(p)),sum(bits)))
    lookup={tuple(s):i for i,s in enumerate(trial.states)};states=[];costs=[];source=[]
    for transaction in product(range(8),repeat=len(trial.base.domains)):
        state=tuple(local[j][0] for j in transaction)
        if state in lookup:
            states.append(state);costs.append(trial.config['swap_cost']*sum(local[j][1] for j in transaction));source.append(lookup[state])
    expanded=copy.copy(trial);expanded.states=tuple(states)
    expanded.values=trial.values[source] if trial.values is not None else None
    if getattr(trial,'native',False):expanded.options=[trial.options[i] for i in source]
    e=[i for i,j in enumerate(source) if j in trial.experiments]
    expanded.public=public_problem(states,trial.base,costs,trial.public.noise_scale,trial.public.policy_version,e)
    expanded.experiments=np.array(e);expanded.targets=np.arange(len(states));expanded.heldout=np.array([],int)
    expanded.diagnostics=diagnose(expanded.public.features,e)
    expanded.alias_source=np.array(source)
    return expanded

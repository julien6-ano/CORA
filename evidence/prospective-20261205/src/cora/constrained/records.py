"""Progressive measurements, episode links and fitted-state diagnostics."""
from pathlib import Path
import numpy as np
from cora.server.storage import append_json,atomic_json,read_json,verify_unit
from cora.server.episodes import record_episode
from cora.server.execution import model_event


class Recorder:
    def __init__(self,folder,trial,seed,budget,channel,context):
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.trial=trial;self.seed=seed;self.budget=budget;self.channel=channel;self.context=context
        self.cache={};self.calls=0;self.events=0

    def diagnostic(self,event):
        model_event(self.folder,self.events,{**event,'context':self.context},self.calls);self.events+=1

    def __call__(self,index,step,phase):
        self.trial.assert_query(index,phase)
        if step!=self.calls:raise ValueError('Noncontiguous measurement stream')
        native=getattr(self.trial,'native',False)
        cache_key=tuple(self.trial.states[index]);cached=cache_key in self.cache
        episode=None
        if native:
            if cached:raw,episode=self.cache[cache_key]
            else:
                episode=f'episodes/query_{step:06d}'
                summary=record_episode(self.folder/episode,self.trial.env,self.trial.policy,self.trial.options[index],
                    self.trial.key(index,self.channel,step),self.trial.config['horizon'],self.trial.config['gamma'],
                    {**self.context,'phase':phase,'organization_index':int(index),'local_states':list(cache_key),
                     'assignments':self.trial.options[index].organization.assignments.tolist()},self.trial.config['chunk_steps'])
                raw=summary['return'];self.cache[cache_key]=(raw,episode)
        else:raw=float(self.trial.values[index])
        noise=0. if phase=='reference' else float(np.random.default_rng(np.random.SeedSequence([self.seed,self.budget,self.channel,step])).normal(scale=self.trial.public.noise_scale))
        record={**self.context,'index':int(index),'step':step,'phase':phase,'seed':self.seed,'budget':self.budget,
                'channel':self.channel,'raw_return':raw,'telemetry_noise':noise,'outcome':raw+noise,
                'episode':episode,'cached_deterministic_return':bool(native and cached),'local_states':list(cache_key),
                'cost':float(self.trial.public.costs[index]),'evaluation_only':phase=='reference'}
        append_json(self.folder/'measurements.jsonl',record);self.calls+=1
        return raw+noise

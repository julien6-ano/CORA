"""One immutable profile worker, with per-procedure durable checkpoints."""
from pathlib import Path
import resource
import time
import jax
import numpy as np
from cora.server.storage import (append_json, atomic_json, attempt, digest, identity,
                                 read_json, seal, verify_unit)
from cora.server.protocols import (CompositionTrial, make_native, native_trial,
                                   profile_id, result_path)
from cora.server.episodes import record_episode, save_arrays
from cora.server.discovery import decide, DISCOVERY


def model_event(directory, number, event, query_position):
    import json
    directory=Path(directory)/'model_events';directory.mkdir(exist_ok=True)
    arrays={};metadata={'query_stream_position':query_position}
    for key,value in event.items():
        if isinstance(value,np.ndarray):arrays[key]=value
        else:metadata[key]=value
    arrays['event_metadata_utf8']=np.frombuffer(json.dumps(metadata).encode(),dtype=np.uint8)
    save_arrays(directory/f'event_{number:06d}.npz',arrays)


def recover_task(task):
    """Recover a sealed attempt if interrupted between inner and outer commit."""
    candidates=[]
    for directory in Path(task).glob('attempt-*'):
        if (directory/'COMPLETED.json').exists() and (directory/'result.json').exists():
            metadata=read_json(directory/'COMPLETED.json')
            candidates.append((metadata['completed_utc'],directory))
    if not candidates:return False
    directory=min(candidates,key=lambda item:item[0])[1]
    verify_unit(directory)
    row=read_json(directory/'result.json')
    atomic_json(Path(task)/'result.json',{**row,'attempt':directory.name})
    seal(task,{'result':'result.json','queries':row['queries']})
    return True


def finish_task(task, directory, row):
    atomic_json(directory / 'result.json', row)
    atomic_json(directory / 'status.json', {'state': 'completed'})
    seal(directory, {'result': 'result.json', 'queries': row['queries']})
    atomic_json(task / 'result.json', {**row, 'attempt': directory.name})
    # The outer seal commits the result and every interrupted attempt as forensic
    # history. No new data may be appended to a completed procedure.
    seal(task, {'result': 'result.json', 'queries': row['queries']})


def reference_native(root, env, trial, profile, config, seed):
    folder = root / 'references' / profile_id(profile) / f'seed_{seed}'
    if (folder / 'COMPLETED.json').exists():
        verify_unit(folder)
        return read_json(folder / 'values.json')
    completed=[p for p in folder.glob('attempt-*') if (p/'COMPLETED.json').exists() and (p/'values.json').exists()]
    if completed:
        directory=min(completed,key=lambda p:read_json(p/'COMPLETED.json')['completed_utc'])
        verify_unit(directory)
        catalogue=read_json(directory/'values.json')
        atomic_json(folder/'values.json',{**catalogue,'attempt':directory.name})
        seal(folder,{'reference_episodes':len(catalogue['values'])*config['reference_repetitions']})
        return read_json(folder/'values.json')
    directory = attempt(folder)
    rows = [];episode_paths=[]
    for index, state in enumerate(trial.options):
        samples = [];paths=[]
        for repeat in range(config['reference_repetitions']):
            metadata = {'run_id':root.name,'protocol':profile['protocol'],'case':profile['case'],
                        'controller':profile['controller'],'method':'reference',
                        'purpose': 'reference', 'seed': seed, 'index': index,
                        'repeat': repeat, 'policy_version': trial.policy.version}
            key = jax.random.PRNGKey(np.random.SeedSequence([seed, 999, index, repeat]).generate_state(1)[0])
            name=f'option_{index:04d}_{repeat:04d}'
            previous=[p/name for p in folder.glob('attempt-*') if (p/name/'COMPLETED.json').exists()]
            if previous:
                episode=sorted(previous)[0];summary=verify_unit(episode)
                if summary['metadata']!=metadata:
                    raise ValueError('Reference episode identity mismatch')
            else:
                episode=directory/name
                summary = record_episode(episode, env,
                            trial.policy, state, key, config['horizon'], config['gamma'],
                            metadata, config['chunk_steps'])
            paths.append(str(episode.relative_to(folder)))
            samples.append(summary)
        rows.append(samples);episode_paths.append(paths)
    catalogue = {'assignments': [s.organization.assignments.tolist() for s in trial.options],
                 'roles': trial.base.organization.roles.tolist(), 'permissions': env.spec.permissions,
                 'policy_version': trial.policy.version, 'speed_caps':trial.policy.speed_caps if hasattr(trial.policy,'speed_caps') else None, 'native_protocol':env.protocol_metadata() if hasattr(env,'protocol_metadata') else {'domain':'test'}, 'bits': trial.public.bits.tolist(),
                 'costs': trial.public.costs.tolist(), 'features': trial.public.features.tolist(),
                 'feature_kind': trial.public.feature_kind,'feature_metadata':trial.public.feature_metadata,
                 'source': 'executed native reference episodes, never supplied to a selector',
                 'episode_paths':episode_paths, 'samples': rows, 'values': [float(np.mean([s['return'] for s in group])) for group in rows],
                 'initial_positions': trial.base.env_state.pos.tolist(),
                 'mission_goals': trial.base.mission_goals.tolist()}
    atomic_json(directory / 'values.json', catalogue)
    atomic_json(directory / 'status.json', {'state': 'completed'})
    seal(directory, {'reference_episodes': len(rows)*config['reference_repetitions']})
    atomic_json(folder / 'values.json', {**catalogue, 'attempt': directory.name})
    seal(folder, {'reference_episodes': len(rows)*config['reference_repetitions']})
    return read_json(folder / 'values.json')


def recorder_check(root, trial, reference, profile, config, seed):
    """One fully recorded same-key scalar/block parity episode per profile."""
    from cora.server.episodes import array_from_episode
    folder=root/'checks'/profile_id(profile)
    if (folder/'COMPLETED.json').exists():
        verify_unit(folder);return
    directory=attempt(folder)
    key=jax.random.PRNGKey(np.random.SeedSequence([seed,999,0,0]).generate_state(1)[0])
    summary=record_episode(directory/'scalar_episode',trial.env,trial.policy,trial.options[0],key,
                config['horizon'],config['gamma'],{'purpose':'technical_same_key_block_parity',
                'seed':seed,'index':0,'policy_version':trial.policy.version},chunk_steps=1)
    reference_folder=root/'references'/profile_id(profile)/f'seed_{seed}'/reference['episode_paths'][0][0]
    if abs(summary['return']-reference['values'][0])>1e-5:
        raise ValueError('Scalar/block native return mismatch')
    for name in read_json(reference_folder/'chunks.json')['schema']:
        if name.startswith("['actions']") or name.endswith('.env_state.pos'):
            np.testing.assert_allclose(array_from_episode(directory/'scalar_episode',name),
                                       array_from_episode(reference_folder,name),atol=1e-6,rtol=1e-6)
    atomic_json(directory/'parity.json',{'all_checks_passed':True,'additional_recorded_episodes':1,
                'same_key':True,'max_return_difference':abs(summary['return']-reference['values'][0]),
                'scope':'Saved same-key scalar/block state and action parity; no oracle supplied to selectors.'})
    atomic_json(directory/'status.json',{'state':'completed'})
    seal(directory,{'all_checks_passed':True})
    atomic_json(folder/'result.json',{'attempt':directory.name,'all_checks_passed':True})
    seal(folder,{'all_checks_passed':True})


class NativeObserver:
    def __init__(self, directory, trial, config, seed, budget, context=None):
        self.directory=directory;self.trial=trial;self.config=config
        self.context=context or {}
        self.seed=seed;self.budget=budget;self.cache={};self.queries=0;self.diagnostics=0
    def diagnostic(self,event):
        model_event(self.directory,self.diagnostics,{**event,'context':self.context,'seed':self.seed,'budget':self.budget},self.queries)
        self.diagnostics+=1
    def __call__(self, index, step, phase):
        if step != self.queries:
            raise ValueError('Query stream must be unique and contiguous')
        channel = 1 if phase == 'discovery' else 2
        cached = self.trial.policy.exploration == 0 and index in self.cache
        if cached:
            raw, episode = self.cache[index]
        else:
            episode = f'episodes/query_{step:06d}'
            key = jax.random.PRNGKey(np.random.SeedSequence([self.seed,self.budget,channel,step,index]).generate_state(1)[0])
            summary = record_episode(self.directory / episode, self.trial.env, self.trial.policy,
                        self.trial.options[index], key, self.config['horizon'], self.config['gamma'],
                        {**self.context,'attempt_id':self.directory.name,'purpose': phase, 'index': int(index), 'query': step, 'seed': self.seed,
                         'budget': self.budget, 'policy_version': self.trial.policy.version},
                        self.config['chunk_steps'])
            raw=summary['return']
            if self.trial.policy.exploration == 0:
                self.cache[index]=(raw,episode)
        sigma=self.config['telemetry_noise_std']
        noise=float(np.random.default_rng(np.random.SeedSequence([self.seed,self.budget,channel,step])).normal(scale=sigma))
        append_json(self.directory/'measurements.jsonl', {**self.context,'seed':self.seed,'budget':self.budget,'step':step,'phase':phase,
                    'index':int(index),'native_return':raw,'telemetry_noise':noise,'outcome':raw+noise,
                    'episode':episode,'cached_deterministic_return':cached,
                    'cost':float(self.trial.public.costs[index]),
                    'assignments':self.trial.options[index].organization.assignments.tolist(),
                    'policy_version':self.trial.policy.version})
        self.queries+=1
        return raw+noise


def composition_task(root, trial, profile, config, seed, method, budget):
    task=(root/result_path(profile,seed,method,budget)).parent
    if (task/'COMPLETED.json').exists():
        verify_unit(task);return
    if recover_task(task):return
    directory=attempt(task);start=time.monotonic();queries=0
    def observe(index, step):
        nonlocal queries
        if index not in trial.experiments or step!=queries:
            raise ValueError('Held-out target queried or nonunique observation stream')
        noise=float(np.random.default_rng(np.random.SeedSequence([seed,budget,811,step])).normal(scale=trial.public.noise_scale))
        outcome=float(trial.values[index]+noise)
        append_json(directory/'measurements.jsonl',{'run_id':root.name,'protocol':profile['protocol'],'case':profile['case'],'controller':'analytic',
                    'method':method,'seed':seed,'budget':budget,'step':step,'phase':'discovery','index':int(index),
                    'oracle_return':float(trial.values[index]),'telemetry_noise':noise,'outcome':outcome,
                    'cost':float(trial.public.costs[index]),'episode':None,
                    'source':'analytic fixed continuation; no physical episode executed'})
        queries+=1;return outcome
    from cora.benchmarks.methods import run_method
    event_number=0
    def diagnostic(event):
        nonlocal event_number
        model_event(directory,event_number,event,queries);event_number+=1
    proposals,logs=run_method(DISCOVERY[method],trial.public,observe,[budget],seed,
                    {'ridge':.01,'diagnostic_scale':1.,'experimental_indices':trial.experiments,
                     'validation_noise_proxy':trial.public.noise_scale,'rage_delta':.05,'rage_rounding_factor':10.,'trace_callback':diagnostic})
    decision=proposals[-1];prediction=np.asarray(decision['predictions'])
    rmse=float(np.sqrt(np.mean((prediction[trial.targets]-trial.values[trial.targets])**2)))
    row={'protocol':profile['protocol'],'case':profile['case'],'controller':'analytic',
         'seed':seed,'method':method,'budget':budget,'queries':queries,'rmse':rmse,
         'elapsed_seconds':time.monotonic()-start,'decision':decision,'discovery_log':logs,
         'experimental_indices':trial.experiments.tolist(),'heldout_indices':trial.targets.tolist(),
         'metadata':trial.metadata,'feature_metadata':trial.public.feature_metadata,'executed_episodes':0}
    finish_task(task,directory,row)


def native_task(root, trial, reference, profile, config, seed, method, budget):
    task=(root/result_path(profile,seed,method,budget)).parent
    if (task/'COMPLETED.json').exists():
        verify_unit(task);return
    if recover_task(task):return
    directory=attempt(task);start=time.monotonic()
    observer=NativeObserver(directory,trial,config,seed,budget,
        {'run_id':root.name,'protocol':profile['protocol'],'case':profile['case'],
         'controller':profile['controller'],'method':method})
    decision=decide(trial.public,observer,budget,seed,method,config)
    if observer.queries!=decision['queries']:
        raise ValueError('Decision/query log mismatch')
    selected=decision['selected_index'];noop=trial.public.noop
    net=np.asarray(reference['values'])-trial.public.costs
    metrics=lambda key: float(np.mean([s[key] for s in reference['samples'][selected]])-np.mean([s[key] for s in reference['samples'][noop]]))
    row={'protocol':profile['protocol'],'case':profile['case'],'controller':profile['controller'],
         'seed':seed,'method':method,'budget':budget,'queries':observer.queries,
         'regret':float(net.max()-net[selected]),'gain':float(net[selected]-net[noop]),
         'net_value':float(net[selected]),'status_quo_value':float(net[noop]),'reference_best_value':float(net.max()),
         'goals_reached':float(np.mean([s['goals_reached'] for s in reference['samples'][selected]])),
         'collisions':float(np.mean([s['collisions'] for s in reference['samples'][selected]])),
         'goals_delta':metrics('goals_reached'),'collisions_delta':metrics('collisions'),
         'proposal_gain':float(net[decision['proposed_index']]-net[noop]),
         'proposal_regret':float(net.max()-net[decision['proposed_index']]),
         'adopted':selected!=noop,'harmful_reference_mean':bool(net[selected]<net[noop]-1e-6),
         'reference_exact':trial.policy.exploration==0,
         'elapsed_seconds':time.monotonic()-start,'decision':decision,
         'executed_episodes':len(list((directory/'episodes').glob('query_*'))),
         'reference_path':str((root/'references'/profile_id(profile)/f'seed_{seed}').relative_to(root))}
    finish_task(task,directory,row)


def execute_profile(root, profile_index):
    root=Path(root);manifest=read_json(root/'run_manifest.json');config=manifest['config']
    profile=config['profiles'][profile_index]
    env=make_native(profile,config) if profile['protocol']!='composition' else None
    for seed in profile['seeds']:
        if all((root/result_path(profile,seed,m,b)).parent.joinpath('COMPLETED.json').exists()
               for m in profile['methods'] for b in profile['budgets']):
            for m in profile['methods']:
                for b in profile['budgets']:
                    verify_unit((root/result_path(profile,seed,m,b)).parent)
            continue
        if env is None:
            trial=CompositionTrial(profile['blocks'],seed,config)
            reference_dir=root/'references'/profile_id(profile)/f'seed_{seed}'
            if not (reference_dir/'COMPLETED.json').exists():
                reference_dir.mkdir(parents=True,exist_ok=True)
                atomic_json(reference_dir/'values.json',{'values':trial.values.tolist(),
                            'assignments':trial.assignments.tolist(),'metadata':trial.metadata,
                            'source':'generated analytic oracle, never passed to algorithms'})
                seal(reference_dir,{'physical_episodes':0})
            else:
                verify_unit(reference_dir)
            for method in profile['methods']:
                for budget in profile['budgets']:
                    composition_task(root,trial,profile,config,seed,method,budget)
        else:
            trial=native_trial(env,profile,config,seed)
            reference=reference_native(root,env,trial,profile,config,seed)
            if seed==profile['seeds'][0]:
                recorder_check(root,trial,reference,profile,config,seed)
            for method in profile['methods']:
                for budget in profile['budgets']:
                    native_task(root,trial,reference,profile,config,seed,method,budget)
        append_json(root/'progress.jsonl',{'profile':profile_id(profile),'seed':seed,'complete':True,
                    'cpu_seconds':time.process_time(),'worker_max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})

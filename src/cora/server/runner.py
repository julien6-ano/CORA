"""Server entrypoint; JAX is imported only after explicit backend selection."""
import argparse
import concurrent.futures
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import traceback
from contextlib import contextmanager, redirect_stdout, redirect_stderr
import time
import uuid
import resource
from cora.server.storage import (ROOT, SCHEMA, append_json, atomic_json, command,
    environment, export_bundle, identity, inventory, lock, now, read_json, run_id,
    sources_identity)


def configure(backend):
    os.environ['JAX_PLATFORMS']='cpu' if backend=='cpu' else 'cuda'
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[key]='1'
    os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']='false'


def process_resources(pid):
    """Observed process counters, not node-wide memory attributed to a job."""
    try:
        status={line.split(':',1)[0]:line.split(':',1)[1].strip()
                for line in Path(f'/proc/{pid}/status').read_text().splitlines() if ':' in line}
        return {'pid':pid,'status':{k:status.get(k) for k in
                ('VmRSS','VmHWM','VmSize','Threads','Cpus_allowed_list')},
                'io':Path(f'/proc/{pid}/io').read_text(),
                'stat':Path(f'/proc/{pid}/stat').read_text()}
    except (OSError,ProcessLookupError):
        return {'pid':pid,'exited_before_sample':True}


def prepare(output, config, backend, pilot=False):
    from cora.server.protocols import expected_results, historical_seeds, validate_config, planned_contrasts
    import copy
    config=copy.deepcopy(config)
    config['analysis']['primary_contrasts']=planned_contrasts(config)
    output=Path(output).resolve();run_id(output.name)
    if output==ROOT or any(output.is_relative_to(ROOT/d) for d in ('src','tests','configs','scripts','paper/aamas')):
        raise ValueError('Output must be outside source directories; use outputs/ or a data directory')
    validate_config(config,historical_seeds(ROOT/'configs'))
    source_hashes=sources_identity()
    fingerprint=identity({'config':config,'sources':source_hashes,'backend':backend,'schema':SCHEMA})
    manifest={'schema_version':SCHEMA,'run_id':output.name,'fingerprint':fingerprint,
              'config':config,'backend':backend,'source_hashes':source_hashes,
              'expected_results':expected_results(config),'pilot':pilot,'training_steps':0}
    if (output/'run_manifest.json').exists():
        if read_json(output/'run_manifest.json')['run_id']!=output.name:
            raise ValueError('Run ID cannot be renamed for execution')
        if read_json(output/'run_manifest.json')['fingerprint']!=fingerprint:
            raise ValueError('Sources/config/backend changed; use a new RUN_ID')
        return output
    if output.exists() and any(output.iterdir()):
        raise ValueError('Unrecognized nonempty output directory')
    output.mkdir(parents=True,exist_ok=True)
    for name in source_hashes:
        target=output/'sources'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/name,target)
    atomic_json(output/'resolved_config.json',config)
    from cora.server.estimates import estimate
    atomic_json(output/'resource_estimate.json',estimate(config))
    (output/'sources/git_diff.patch').write_text(command(['git','diff','--binary','HEAD']))
    atomic_json(output/'run_manifest.json',manifest)
    atomic_json(output/'status.json',{'state':'prepared','created_utc':now()})
    return output


def assert_sources(root):
    manifest=read_json(Path(root)/'run_manifest.json')
    if manifest['source_hashes']!=sources_identity():
        raise ValueError('Executable sources differ from frozen run; use a new RUN_ID')


def run(root, workers, backend, resume=False):
    root=Path(root).resolve()
    if workers<1:
        raise ValueError('Positive worker count required')
    if backend=='gpu' and workers!=1:
        raise ValueError('Use one GPU worker to avoid uncontrolled GPU memory contention')
    with lock(root/'run.lock'):
        manifest=read_json(root/'run_manifest.json');assert_sources(root)
        if manifest['backend']!=backend:
            raise ValueError('Backend differs from the frozen run')
        if (root/'sessions').exists() and not resume:
            raise ValueError('Run has previous sessions; pass --resume')
        configure(backend)
        try:
            env=environment(backend)
        except BaseException as error:
            append_json(root/'preflight_failures.jsonl',{'utc':now(),'error':str(error),'traceback':traceback.format_exc()})
            traceback.print_exc()
            atomic_json(root/'status.json',{'state':'preflight_failed','utc':now()})
            export_bundle(root)
            raise
        sessions=root/'sessions';sessions.mkdir(exist_ok=True)
        previous=sorted(sessions.glob('*/environment.json'))
        signature=lambda e:{'backend':e['backend'],'architecture':e['architecture'],
            'jax_x64':e['jax_x64'],'matmul_precision':e['matmul_precision'],
            'jaxmarl_source_sha256':e['jaxmarl_source_sha256'],
            'packages':{k:v for k,v in e['packages'].items() if k.lower().startswith(('jax','numpy','scipy','flax','chex','optax','distrax'))}}
        if previous and signature(read_json(previous[0]))!=signature(env):
            raise ValueError('Numerical environment changed; use a new RUN_ID')
        session=sessions/(now().replace(':','-')+'_'+uuid.uuid4().hex[:8]);session.mkdir()
        atomic_json(session/'environment.json',env)
        atomic_json(session/'command.json',{'argv':sys.argv,'workers':workers,'backend':backend})
        atomic_json(root/'status.json',{'state':'running','session':str(session.relative_to(root))})
        stop=threading.Event();processes={};mutex=threading.Lock()
        def interrupted(signum,frame):
            stop.set()
            with mutex:
                for p in processes.values():
                    if p.poll() is None:
                        os.killpg(p.pid,signal.SIGTERM)
        # OAR checkpoint warning is SIGUSR2, before the hard walltime limit.
        old={s:signal.signal(s,interrupted) for s in (signal.SIGINT,signal.SIGTERM,signal.SIGUSR2)}
        def job(index):
            if stop.is_set():
                return
            log=session/f'profile_{index}.log'
            with log.open('ab',buffering=0) as stream:
                worker_env=os.environ.copy()
                worker_env['PYTHONPATH']=str(root/'sources/src')+os.pathsep+worker_env.get('PYTHONPATH','')
                affinity=[]
                if os.environ.get('CORA_PIN_WORKERS')=='1':
                    cores=sorted(os.sched_getaffinity(0))
                    # Jobs are scheduled dynamically: use disjoint CPU sets by
                    # executor thread rather than by profile index.
                    slot=int(threading.current_thread().name.rsplit('_',1)[1])
                    assigned=cores[slot::workers]
                    if not assigned:raise ValueError('More workers than allocated CPU IDs')
                    affinity=['taskset','-c',','.join(map(str,assigned))]
                process=subprocess.Popen(affinity+[sys.executable,'-m','cora.server.runner','worker',
                    '--output',str(root),'--profile-index',str(index),'--backend',backend],
                    stdout=stream,stderr=subprocess.STDOUT,env=worker_env,cwd=root/'sources',start_new_session=True)
                with mutex:
                    processes[index]=process
                    if stop.is_set():
                        os.killpg(process.pid,signal.SIGTERM)
                code=process.wait()
                with mutex:
                    processes.pop(index,None)
                if code and not stop.is_set():
                    raise RuntimeError(f'Profile {index} failed with exit {code}; inspect {log}')
        error=None
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                pending={pool.submit(job,i) for i in range(len(manifest['config']['profiles']))}
                while pending:
                    done,pending=concurrent.futures.wait(pending,timeout=10,return_when=concurrent.futures.FIRST_COMPLETED)
                    with mutex:
                        sampled=[process_resources(p.pid) for p in processes.values()]
                    usage=resource.getrusage(resource.RUSAGE_CHILDREN)
                    append_json(root/'resources.jsonl',{'captured_utc':now(),'running_workers':len(sampled),
                        'workers':sampled,'parent':process_resources(os.getpid()),
                        'completed_children_usage':{'user_seconds':usage.ru_utime,'system_seconds':usage.ru_stime,
                            'max_single_child_rss_kib':usage.ru_maxrss,
                            'scope':'cumulative session children; RSS is maximum of individual children, not their sum'},
                        'load_average':os.getloadavg(),'memory_info':Path('/proc/meminfo').read_text() if Path('/proc/meminfo').exists() else None})
                    for future in done:
                        try:
                            future.result()
                        except BaseException:
                            interrupted(signal.SIGTERM, None)
                            raise
            coverage=inventory(root)
            atomic_json(root/'coverage.json',coverage)
            if not stop.is_set() and coverage['complete']:
                from cora.server.analysis import analyze
                analyze(root,render=False)
                if manifest.get('pilot'):
                    from cora.server.estimates import pilot_measurement
                    pilot_measurement(root)
                state='completed'
            else:
                state='interrupted'
        except BaseException as exc:
            error=exc;state='failed';interrupted(signal.SIGTERM,None)
            atomic_json(session/'error.json',{'type':type(exc).__name__,'message':str(exc),'utc':now(),'traceback':traceback.format_exc()})
        finally:
            for s,handler in old.items():
                signal.signal(s,handler)
            atomic_json(root/'status.json',{'state':state,'finished_utc':now()})
            export_bundle(root)
        if error:
            raise error
        if stop.is_set():
            raise SystemExit(130)


def pilot_config(config):
    import copy
    cfg=copy.deepcopy(config)
    cfg['pilot_target_config']=copy.deepcopy(config)
    for i,p in enumerate(cfg['profiles']):
        p['seeds']=[31000+100*i]
        p['budgets']=[8]
    cfg['analysis']['primary_budget']={p:8 for p in ('attribution','controller','composition')}
    cfg['version']='defensibility-v1'
    return cfg


@contextmanager
def launch_log(root):
    class Tee:
        def __init__(self, console, log):self.console=console;self.log=log
        def write(self, text):
            self.console.write(text);self.log.write(text);self.log.flush()
            return len(text)
        def flush(self):self.console.flush();self.log.flush()
        def __getattr__(self,key):return getattr(self.console,key)
    folder=Path(root)/'launches';folder.mkdir(exist_ok=True)
    with (folder/(now().replace(':','-')+'_'+uuid.uuid4().hex[:8]+'.log')).open('w') as log:
        with redirect_stdout(Tee(sys.stdout,log)),redirect_stderr(Tee(sys.stderr,log)):
            yield


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('prepare','run','worker','export','analyze','pilot'))
    parser.add_argument('--output',required=True);parser.add_argument('--config',default=str(ROOT/'configs/defensibility.json'))
    parser.add_argument('--backend',choices=('cpu','gpu'),default='cpu')
    parser.add_argument('--workers',type=int,default=4);parser.add_argument('--resume',action='store_true')
    parser.add_argument('--profile-index',type=int);parser.add_argument('--render',action='store_true')
    args=parser.parse_args();configure(args.backend)
    if args.command in ('prepare','run','pilot'):
        from cora.server.protocols import default_config
        cfg=read_json(args.config)
        if args.command=='pilot':
            cfg=pilot_config(cfg)
        root=prepare(args.output,cfg,args.backend,args.command=='pilot')
        if args.command!='prepare':
            with launch_log(root):
                run(root,args.workers,args.backend,args.resume)
        else:
            print(root/'run_manifest.json')
    elif args.command=='worker':
        assert_sources(args.output)
        from cora.server.execution import execute_profile
        manifest=read_json(Path(args.output)/'run_manifest.json')
        if args.profile_index is None or not 0<=args.profile_index<len(manifest['config']['profiles']):
            raise ValueError('Valid internal profile index required')
        with lock(Path(args.output)/f'worker_{args.profile_index}.lock'):
            execute_profile(args.output,args.profile_index)
    elif args.command=='export':
        print(export_bundle(args.output))
    else:
        from cora.server.analysis import analyze
        analyze(args.output,render=args.render)

if __name__=='__main__':
    main()

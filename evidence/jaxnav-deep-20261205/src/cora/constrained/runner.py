"""Frozen v2 deployment runner. Final assessment fails closed on open gates."""
import argparse
import copy
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid
from cora.server.storage import (ROOT,SCHEMA,atomic_json,read_json,identity,sources_identity,
    environment,inventory,export_bundle,append_json,lock,run_id,now)
from .protocols import validate_config,expected_results,work_items


def stage_config(config,stage):
    c=copy.deepcopy(config)
    if stage!='final':
        c['pilot_target_config']=copy.deepcopy(config)
        c['assessment_role']='resource_pilot' if stage=='pilot' else 'development'
        for i,p in enumerate(c['profiles']):
            p['seeds']=[(51000 if stage=='pilot' else 50000)+i]
            p['budgets']=[0] if p['protocol']=='implicit' else [8]
        c['analysis']['primary_budget']={k:(0 if k=='implicit' else 8) for k in c['analysis']['primary_budget']}
    else:c['assessment_role']='independent_assessment'
    c['stage']=stage
    return c


def final_gate(review,source_hashes):
    if not review:raise ValueError('Milestone A unresolved: final campaign not launched without a substantive priority review')
    r=read_json(review)
    if r.get('decision')!='proceed_to_independent_assessment' or not r.get('substantive_difference') or len(r.get('primary_sources',[]))<2:
        raise ValueError('Milestone A not passed; more experiments do not establish novelty')
    if r.get('source_fingerprint')!=identity(source_hashes) or not r.get('technical_validation'):
        raise ValueError('Review/technical validation does not cover these frozen sources')
    return r


def check_seeds(config,output):
    from cora.server.protocols import historical_seeds
    # The prospective v2 configuration is not evidence of a past execution.
    existing=set()
    for p in (ROOT/'configs').glob('*.json'):
        if read_json(p).get('version')=='constrained-v2':continue
        def visit(x):
            if isinstance(x,dict):
                for k,v in x.items():
                    if k in ('seeds','pilot_seeds') and isinstance(v,list):existing.update(n for n in v if type(n) is int)
                    else:visit(v)
            elif isinstance(x,list):
                for v in x:visit(v)
        visit(read_json(p))
    for p in (ROOT/'outputs').glob('*/run_manifest.json'):
        if p.parent.resolve()==output:continue
        for profile in read_json(p).get('config',{}).get('profiles',[]):existing.update(profile.get('seeds',[]))
    for p in (ROOT/'outputs/server_runs').glob('*/run_manifest.json'):
        if p.parent.resolve()==output:continue
        # Imported runs of this same pilot can be deliberately reconstructed;
        # executing their reserved cohort again under another RUN_ID is refused.
        for profile in read_json(p).get('config',{}).get('profiles',[]):existing.update(profile.get('seeds',[]))
    used={s for p in config['profiles'] for s in p['seeds']}
    if used&existing:raise ValueError('Seeds overlap executed/reserved historical configurations: '+str(sorted(used&existing)[:5]))


def prepare(output,config,stage,review=None):
    output=Path(output).resolve();run_id(output.name)
    if output==ROOT or any(output.is_relative_to(ROOT/p) for p in ('src','tests','configs','scripts','paper')):raise ValueError('Output must be outside scientific source directories')
    config=stage_config(config,stage);validate_config(config)
    hashes=sources_identity();fingerprint=identity({'config':config,'sources':hashes,'backend':'cpu','schema':SCHEMA})
    if (output/'run_manifest.json').exists():
        m=read_json(output/'run_manifest.json')
        if m['fingerprint']!=fingerprint or m['run_id']!=output.name:raise ValueError('Source/config/version changed; use a new RUN_ID and independent cohort')
        return output
    if stage=='final':gate=final_gate(review,hashes)
    else:gate={'decision':'technical_only','novelty_claimed':False}
    check_seeds(config,output)
    if output.exists() and any(output.iterdir()):raise ValueError('Unrecognized nonempty output')
    output.mkdir(parents=True,exist_ok=True)
    for name in hashes:
        dest=output/'sources'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
    manifest={'schema_version':SCHEMA,'run_id':output.name,'config':config,'fingerprint':fingerprint,'backend':'cpu',
              'source_hashes':hashes,'expected_results':expected_results(config),'training_steps':0,
              'pilot':stage!='final','stage':stage,'gate':gate}
    atomic_json(output/'run_manifest.json',manifest);atomic_json(output/'resolved_config.json',config)
    from .analysis import contrasts_plan
    atomic_json(output/'preregistered_contrasts.json',contrasts_plan(config))
    from cora.server.storage import command
    (output/'git_diff.patch').write_text(command(['git','diff','--binary','HEAD']))
    atomic_json(output/'status.json',{'state':'prepared','stage':stage,'utc':now()})
    return output


def worker(root,slot,workers):
    from cora.server.runner import assert_sources
    from .execution import execute_item
    root=Path(root);assert_sources(root);manifest=read_json(root/'run_manifest.json');c=manifest['config'];envs={}
    with lock(root/f'worker_{slot}.lock'):
        for position,(i,seed) in enumerate(work_items(c)):
            if position%workers!=slot:continue
            p=c['profiles'][i]
            if p['protocol']=='physical' and i not in envs:
                from .native import ConstrainedJaxNav
                envs[i]=ConstrainedJaxNav(p['blocks'],p['scene'],c['horizon'])
            append_json(root/'progress.jsonl',{'utc':now(),'slot':slot,'profile':i,'seed':seed,'state':'started'})
            execute_item(root,c,p,seed,envs.get(i))
            append_json(root/'progress.jsonl',{'utc':now(),'slot':slot,'profile':i,'seed':seed,'state':'completed'})


def run(root,workers=4,cores=8,wall_seconds=3600,ledger=None,worker_module="cora.constrained.runner"):
    from cora.server.runner import assert_sources,configure,process_resources
    from .budget import reserve,finish
    root=Path(root);m=read_json(root/'run_manifest.json');assert_sources(root)
    if not 1<=workers<=cores:raise ValueError('Workers must fit allocated CPUs')
    configure('cpu');allowed=sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0,allowed[:min(cores,len(allowed))])
    session=root/'sessions'/uuid.uuid4().hex;session.mkdir(parents=True)
    ledger=Path(ledger or root.parent/'constrained_budget.json');allocation=uuid.uuid4().hex
    external=bool(os.environ.get('CORA_OAR_RESERVED'))
    if not external:reserve(ledger,allocation,m['stage'],cores,wall_seconds,{'run_id':root.name})
    start=time.monotonic();children=[];interrupted=False
    def stop(signum=None,frame=None):
        nonlocal interrupted
        interrupted=True
        for child in children:
            if child.poll() is None:
                try:os.killpg(child.pid,signal.SIGTERM)
                except ProcessLookupError:pass
    with lock(root/'run.lock'):
        previous={s:signal.signal(s,stop) for s in (signal.SIGINT,signal.SIGTERM,signal.SIGUSR2)}
        try:
            env=environment('cpu');atomic_json(session/'environment.json',env)
            signatures=[read_json(p) for p in (root/'sessions').glob('*/environment.json') if p.parent!=session]
            for old in signatures:
                keys=('jaxmarl_source_sha256','architecture','jax_x64','matmul_precision')
                if any(old[k]!=env[k] for k in keys) or any(old['packages'].get(k)!=v for k,v in env['packages'].items() if k.lower().startswith(('jax','numpy','scipy'))):raise ValueError('Numerical environment changed')
            atomic_json(session/'command.json',{'argv':sys.argv,'workers':workers,'cores':cores,'wall_seconds':wall_seconds})
            atomic_json(root/'status.json',{'state':'running','stage':m['stage'],'session':session.name})
            cpu_ids=sorted(os.sched_getaffinity(0))
            if workers>len(cpu_ids):raise ValueError('Actual allocation has fewer CPU IDs than workers')
            for slot in range(workers):
                log=(session/f'worker_{slot}.log').open('wb')
                env=os.environ.copy();env['PYTHONPATH']=str(root/'sources/src')
                command=['taskset','-c',','.join(map(str,cpu_ids[slot::workers])),sys.executable,'-m',worker_module,'worker','--output',str(root),'--slot',str(slot),'--workers',str(workers)]
                child=subprocess.Popen(command,cwd=root/'sources',env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);log.close();children.append(child)
            while any(p.poll() is None for p in children):
                append_json(root/'resources.jsonl',{'utc':now(),'processes':[process_resources(p.pid) for p in children if p.poll() is None],
                            'cores':cores,'elapsed_seconds':time.monotonic()-start})
                if time.monotonic()-start>=max(1,wall_seconds-30):stop()
                if any(p.poll() not in (None,0) for p in children) and not interrupted:raise RuntimeError('Worker failed; inspect saved logs')
                time.sleep(.2 if os.environ.get('CORA_TEST_FAST') else 2)
            if not interrupted and any(p.returncode for p in children):raise RuntimeError('Worker failed')
            coverage=inventory(root);atomic_json(root/'coverage.json',coverage)
            if coverage['complete'] and not interrupted:
                from cora.server.analysis import analyze
                analyze(root,False)
                if m['config']['version']=='augmentation-v1':
                    from cora.reconfiguration.analysis import pilot_measurement
                else:
                    from .estimates import pilot_measurement
                if m['pilot']:pilot_measurement(root)
                state='completed'
            else:state='interrupted'
            atomic_json(root/'status.json',{'state':state,'finished_utc':now(),'stage':m['stage']})
        except BaseException as error:
            import traceback
            stop();atomic_json(session/'error.json',{'error':str(error),'traceback':traceback.format_exc()})
            atomic_json(root/'status.json',{'state':'failed','utc':now(),'stage':m['stage']});raise
        finally:
            stop()
            for child in children:child.wait()
            for s,h in previous.items():signal.signal(s,h)
            export_bundle(root)
            if not external:finish(ledger,allocation,time.monotonic()-start)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('prepare','run','worker','analyze','export'))
    p.add_argument('--output',required=True);p.add_argument('--config',default=str(ROOT/'configs/constrained_v2.json'))
    p.add_argument('--stage',choices=('development','pilot','final'),default='pilot');p.add_argument('--review')
    p.add_argument('--workers',type=int,default=4);p.add_argument('--cores',type=int,default=8);p.add_argument('--slot',type=int)
    p.add_argument('--wall-seconds',type=int,default=3600);p.add_argument('--ledger');p.add_argument('--resume',action='store_true');p.add_argument('--render',action='store_true')
    a=p.parse_args()
    from cora.server.runner import configure
    configure('cpu')
    if a.command in ('prepare','run'):
        root=prepare(a.output,read_json(a.config),a.stage,a.review)
        from .estimates import estimate
        atomic_json(root/'resource_estimate.json',estimate(read_json(root/'resolved_config.json')))
        if a.command=='run':
            if (root/'sessions').exists() and not a.resume:raise ValueError('Pass --resume to continue existing sessions')
            run(root,a.workers,a.cores,a.wall_seconds,a.ledger)
        print(root)
    elif a.command=='worker':
        if a.slot is None or not 0<=a.slot<a.workers:raise ValueError('Valid worker slot required')
        worker(a.output,a.slot,a.workers)
    elif a.command=='export':print(export_bundle(a.output))
    else:
        from .analysis import analyze
        print(analyze(a.output,a.render))

if __name__=='__main__':main()

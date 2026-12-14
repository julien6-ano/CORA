"""SSH/OAR controller. No scientific computation runs on the site frontend."""
import argparse
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
import time
import uuid
from cora.server.storage import ROOT, atomic_json, digest, identity, lock, now, read_json, run_id


def checked_config(config):
    c=dict(config)
    for key in ('host','jump','cluster','queue'):
        if not re.fullmatch(r'[A-Za-z0-9@_.-]+',c[key]) or c[key].startswith('-'):
            raise ValueError('Invalid SSH/OAR identifier: '+key)
    base=PurePosixPath(c['remote_base'])
    if not base.is_absolute() or '..' in base.parts or not re.fullmatch(r'/[A-Za-z0-9_./-]+',str(base)):
        raise ValueError('Use an absolute portable remote_base without shell expansion')
    for key in ('cores','workers','checkpoint_seconds','poll_seconds','max_jobs'):
        if not isinstance(c[key],int) or c[key]<1:raise ValueError('Positive integer required: '+key)
    if c['workers']>c['cores']:raise ValueError('workers exceeds allocated cores')
    for key in ('pilot_walltime','main_walltime'):
        if not re.fullmatch(r'\d{2}:\d{2}:\d{2}',c[key]):raise ValueError('Walltime requires HH:MM:SS')
        h,m,s=map(int,c[key].split(':'));seconds=h*3600+m*60+s
        if m>59 or s>59 or seconds<=c['checkpoint_seconds'] or seconds>13*3600:
            raise ValueError('Walltime must exceed checkpoint warning and be <=13 hours')
    if c.get('scientific_protocol') in ('constrained-v2','augmentation-v1'):
        if (c['cores'],c['workers'])!=(8,4):raise ValueError('v2 requires a separately identified hardware pilot before changing 8 cores/4 workers')
        for key in ('protocol_config','priority_review'):
            path=PurePosixPath(c[key])
            if path.is_absolute() or '..' in path.parts or not re.fullmatch(r'[A-Za-z0-9_./-]+',str(path)):raise ValueError('Portable repository-relative '+key+' required')
    return c


class Remote:
    def __init__(self,config):self.config=checked_config(config)
    @property
    def ssh(self):
        return ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=20','-o','ServerAliveInterval=20',
                '-o','ServerAliveCountMax=3','-o','StrictHostKeyChecking=accept-new','-J',self.config['jump']]
    def shell(self,script,timeout=120):
        p=subprocess.run(self.ssh+[self.config['host'],script],capture_output=True,text=True,timeout=timeout)
        if p.returncode:raise RuntimeError(f'SSH failed ({p.returncode}): {p.stderr.strip()}\n{p.stdout.strip()}')
        return p.stdout
    def command(self,args,timeout=120):return self.shell(shlex.join(map(str,args)),timeout)
    def python(self,source,*args,timeout=120):return self.command(['python3','-c',source,*args],timeout)
    def rsync(self,source,destination,upload=False):
        transport=shlex.join(self.ssh)
        remote=self.config['host']+':'
        args=['rsync','-a','--partial','--checksum','-e',transport]
        args += [str(source),remote+str(destination)] if upload else [remote+str(source),str(destination)]
        subprocess.run(args,check=True,timeout=3600)


def doctor(remote):
    code="""import os,json,subprocess,urllib.request,sys
v=os.statvfs(os.environ['HOME'])
out={'hostname':os.uname().nodename,'python':sys.version,'home':os.environ['HOME'],
     'filesystem_available_bytes':v.f_bavail*v.f_frsize,'filesystem_available_inodes':v.f_favail}
for name,cmd in {'quota':['quota','-s'],'quota_exact':['quota','-w','-p'],'disk':['df','-h',os.environ['HOME']], 'jobs':['oarstat','-u','-J'], 'oarversion':['oarsub','--version']}.items():
 p=subprocess.run(cmd,capture_output=True,text=True);out[name]={'code':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
for cluster in ('paradoxe','parasilo'):
 try:out[cluster]=json.load(urllib.request.urlopen('https://api.grid5000.fr/stable/sites/rennes/clusters/'+cluster+'/nodes/'+cluster+'-1.json',timeout=30))
 except Exception as e:out[cluster]={'error':str(e)}
print(json.dumps(out))"""
    return json.loads(remote.python(code))


def quota_capacity(report):
    """Linux quota -w -p: 1-KiB blocks and raw grace timestamps, no units."""
    rows=[]
    for line in report.get('quota_exact',{}).get('stdout','').splitlines():
        fields=line.split()
        if len(fields)<9:continue
        try:used,soft,hard,grace,files,fsoft,fhard,fgrace=[int(s.rstrip('*')) for s in fields[-8:]]
        except ValueError:continue
        if (soft and used>soft) or (fsoft and files>fsoft):raise ValueError('Home soft quota exceeded; refuse a new allocation before any upload or OAR submission')
        limits=[v-used for v in (soft,hard) if v];flimits=[v-files for v in (fsoft,fhard) if v]
        rows.append((min(limits)*1024 if limits else report['filesystem_available_bytes'],
                     min(flimits) if flimits else report['filesystem_available_inodes']))
    if not rows:raise ValueError('Cannot establish quota bytes AND inodes from raw quota output; no job submitted')
    return {'available_bytes':min(report['filesystem_available_bytes'],*(r[0] for r in rows)),
            'available_inodes':min(report['filesystem_available_inodes'],*(r[1] for r in rows))}


def state_dir(identifier):
    run_id(identifier);return ROOT/'outputs/grid5000'/identifier


def oar_state(remote,job):
    text=remote.command(['oarstat','-f','-j',str(job),'-J'])
    value=json.loads(text)
    if str(job) in value:return value[str(job)]
    if isinstance(value,dict) and value.get('id')==job:return value
    raise RuntimeError('OAR did not return job '+str(job)+'; no replacement submitted')


def submit(remote,folder,state):
    c=state['config'];nonce=uuid.uuid4().hex[:10]
    control=state['control'];phase=state['phase']
    wall=c['pilot_walltime'] if phase=='pilot' else c['main_walltime']
    name='cora-'+phase+'-'+state['run_id'][-28:]+'-'+nonce
    job_args=['bash',state['release']+'/CORA/scripts/grid5000_job.sh',state['release'],
                       state['remote_output'],phase,str(c['workers']),control]
    v2=c.get('scientific_protocol') in ('constrained-v2','augmentation-v1')
    seconds=sum(v*k for v,k in zip(map(int,wall.split(':')),(3600,60,1)))
    if v2:job_args+=[c['scientific_protocol'],str(seconds),c['protocol_config'],str(c['cores'])]
    command=shlex.join(job_args)
    args=['oarsub','-q',c['queue'],'-p',"cluster='"+c['cluster']+"'",'-l',
          f"host=1/core={c['cores']},walltime={wall}",
          '--checkpoint',str(c['checkpoint_seconds']),'-n',name,
          '-O',control+'/'+nonce+'.stdout','-E',control+'/'+nonce+'.stderr',command]
    if phase=='main':args[1:1]=['-t','night']
    intent={'name':name,'argv':args,'utc':now(),'state':'submitting'}
    state['submission_intent']=intent;atomic_json(folder/'state.json',state)
    if v2:
        if c.get('scientific_protocol')=='augmentation-v1':
            remote_budget(remote,state,'carryover','legacy-local-OAR-history',{'allocations':legacy_allocations(c)})
        # Reserve before contacting OAR. Unknown submission outcomes retain the
        # full allocation; neither transport errors nor setup failures erase it.
        intent['allocation_id']=name
        remote_budget(remote,state,'reserve',name,{'stage':'pilot' if phase=='pilot' else 'final',
                      'cores':c['cores'],'seconds':seconds,'metadata':{'run_id':state['run_id'],'oar_name':name}})
        atomic_json(folder/'state.json',state)
    # A transport failure may occur AFTER OAR accepted the request. Never retry
    # this operation automatically; preserve its unique name for reconciliation.
    output=remote.command(args)
    (folder/(nonce+'-oarsub.txt')).write_text(output)
    match=re.search(r'^OAR_JOB_ID=(\d+)\s*$',output,re.M)
    if not match:raise RuntimeError('Submission outcome ambiguous; inspect OAR with unique job name '+name)
    job=int(match.group(1));intent.update(state='submitted',job_id=job)
    state['jobs'].append(dict(intent));state.pop('submission_intent',None)
    atomic_json(folder/'state.json',state)
    print('OAR_JOB_ID='+str(job),flush=True)
    return job


def legacy_allocations(config):
    """Conservative accounting from project controller/OAR records, no SSH."""
    found={}
    for path in (ROOT/'outputs/grid5000').glob('*/state.json'):
        previous=read_json(path)
        if previous['config']['remote_base']!=config['remote_base']:continue
        for item in previous.get('jobs',[]):
            if item.get('allocation_id'):continue  # Already uses the shared ledger.
            name='legacy-oar-'+str(item['job_id'])
            evidence=path.parent/('oar-'+str(item['job_id'])+'.json')
            info=read_json(evidence) if evidence.exists() else {}
            wall=previous['config']['pilot_walltime' if previous['phase']=='pilot' else 'main_walltime']
            seconds=sum(int(v)*k for v,k in zip(wall.split(':'),(3600,60,1)))
            cores=previous['config']['cores']
            row={'stage':'pilot' if previous['phase']=='pilot' else 'final','cores':cores,
                'reserved_core_hours':cores*seconds/3600,'state':'unknown_legacy_outcome',
                'metadata':{'oar_job_id':item['job_id'],'local_controller':str(path.relative_to(ROOT))}}
            start=info.get('startTime',info.get('start_time'));stop=info.get('stopTime',info.get('stop_time'))
            if start and stop and float(stop)>=float(start):
                row.update(actual_core_hours=cores*(float(stop)-float(start))/3600,state='completed')
            found[name]=row
    return found


def remote_budget(remote,state,operation,identifier,payload):
    """Standard-library accounting on frontend, never a simulation there."""
    code="""import sys,json,runpy
sys.path.insert(0,sys.argv[1]+'/CORA/src')
m=runpy.run_path(sys.argv[1]+'/CORA/src/cora/constrained/budget.py')
print(json.dumps(m[sys.argv[3]](sys.argv[2],sys.argv[4],**json.loads(sys.argv[5]))))"""
    path=state['config']['remote_base']+'/constrained-allocation-ledger.json'
    return json.loads(remote.python(code,state['release'],path,operation,identifier,json.dumps(payload)))


def settle_allocation(remote,state,item,info):
    if state['config'].get('scientific_protocol') not in ('constrained-v2','augmentation-v1') or 'allocation_id' not in item:return
    # Missing scheduler timing is not guessed; retain the entire reservation.
    start=info.get('startTime',info.get('start_time'));stop=info.get('stopTime',info.get('stop_time'))
    if start and stop and float(stop)>=float(start):
        remote_budget(remote,state,'finish',item['allocation_id'],{'elapsed_seconds':float(stop)-float(start)})


def pilot_gate(folder,config,pilot_identifier):
    """A main launch requires a completed, matching pilot and explicit disk allowance."""
    p=read_json(state_dir(pilot_identifier)/'state.json')
    if p['phase']!='pilot' or p.get('outcome')!='completed':raise ValueError('A completed pilot is required')
    # Sources and full original scientific config are checked against the
    # actual imported pilot manifest, not a user-edited controller outcome.
    root=ROOT/'outputs/server_runs'/pilot_identifier
    manifest=read_json(root/'run_manifest.json')
    from cora.server.storage import sources_identity
    if manifest['source_hashes']!=sources_identity():raise ValueError('Sources changed since pilot; run a new pilot')
    target=config.get('protocol_config','configs/defensibility.json')
    if manifest['config']['pilot_target_config']!=read_json(ROOT/target):
        raise ValueError('Scientific configuration changed since pilot')
    if p['config']['cluster']!=config['cluster'] or p['config']['workers']!=config['workers'] or p['config']['cores']!=config['cores']:
        raise ValueError('Pilot resources differ; run a matching pilot')
    return read_json(root/'pilot_measurement.json')


def launch(config,identifier,phase,pilot=None,storage_gib=None):
    folder=state_dir(identifier);folder.mkdir(parents=True,exist_ok=True)
    remote=Remote(config)
    with lock(folder/'controller.lock'):
        if (folder/'state.json').exists():raise ValueError('RUN_ID exists; use watch/status/retrieve instead')
        pilot_data=None
        if phase=='main':
            if config.get('scientific_protocol') in ('constrained-v2','augmentation-v1'):
                from cora.server.storage import sources_identity
                if config.get('scientific_protocol')=='augmentation-v1':
                    from cora.reconfiguration.campaign import final_gate
                    final_gate(ROOT/config['priority_review'],sources_identity(),read_json(ROOT/config['protocol_config']))
                else:
                    from cora.constrained.runner import final_gate
                    final_gate(ROOT/config['priority_review'],sources_identity())
            if not pilot or not storage_gib:raise ValueError('main requires --pilot RUN_ID and --storage-gib verified persistent allowance')
            pilot_data=pilot_gate(folder,config,pilot)
            # Conservative planning includes raw+export and per-query diagnostics.
            target=pilot_data['target_protocol_resource_counts']
            projected=2*(pilot_data['max_episode_bytes']*target['physical_episode_ceiling']+
                         pilot_data['max_model_event_bytes']*target['logical_query_ceiling'])
            if storage_gib*1024**3<1.5*projected:
                raise ValueError(f'Declared persistent allowance too small: pilot planning estimate {projected/1024**3:.1f} GiB (raw+export), plus 50% margin')
        report=doctor(remote);atomic_json(folder/'discovery.json',report)
        if config.get('scientific_protocol') in ('constrained-v2','augmentation-v1'):
            capacity=quota_capacity(report);atomic_json(folder/'quota_capacity.json',capacity)
            required=2*1024**3 if pilot_data is None else max(2*1024**3,1.5*projected)
            inodes=10000 if pilot_data is None else 3*pilot_data['target_protocol_resource_counts'].get('file_ceiling',0)
            if capacity['available_bytes']<required or capacity['available_inodes']<inodes:
                raise ValueError('Measured home bytes/inodes cannot hold raw traces and export with margin; no job submitted')
        archive=folder/'CORA-server.tar.gz'
        subprocess.run([sys.executable,str(ROOT/'scripts/prepare_server.py'),'--output',str(archive)],check=True)
        sha=digest(archive);base=config['remote_base']
        release=base+'/releases/'+identifier+'-'+sha[:12];control=base+'/control/'+identifier
        output=base+'/runs/'+identifier
        remote.command(['mkdir','-p',release,control,base+'/runs'])
        remote.rsync(archive,release+'/source.tar.gz',upload=True)
        code="""import hashlib,tarfile,sys,json
from pathlib import Path
p=Path(sys.argv[1]);b=p/'source.tar.gz'
assert hashlib.sha256(b.read_bytes()).hexdigest()==sys.argv[2]
with tarfile.open(b) as t:
 for m in t.getmembers():
  assert m.name.startswith('CORA/') and '..' not in Path(m.name).parts and m.isfile()
 t.extractall(p,filter='data')
print('Source archive verified')"""
        print(remote.python(code,release,sha).strip(),flush=True)
        state={'version':1,'run_id':identifier,'phase':phase,'created_utc':now(),'config':config,
               'release':release,'control':control,'remote_output':output,'archive_sha256':sha,
               'pilot_run_id':pilot,'storage_allowance_gib':storage_gib,'pilot_measurement':pilot_data,'jobs':[]}
        atomic_json(folder/'state.json',state)
        remote.rsync(folder/'state.json',control+'/launch.json',upload=True)
        if phase=='main' and config.get('scientific_protocol') in ('constrained-v2','augmentation-v1'):
            review_payload=read_json(ROOT/config['priority_review'])
            if config.get('scientific_protocol')=='augmentation-v1':
                pilot_name=Path(review_payload['pilot_output']).name
                if pilot_name!=pilot:raise ValueError('Reviewed pilot differs from launcher pilot')
                review_payload['pilot_output']=config['remote_base']+'/runs/'+pilot_name
                translated=folder/'execution-priority-review.json';atomic_json(translated,review_payload)
                remote.rsync(translated,control+'/priority-review.json',upload=True)
            else:
                remote.rsync(ROOT/config['priority_review'],control+'/priority-review.json',upload=True)
        submit(remote,folder,state)
    return folder


def reconcile(remote,state,folder):
    if 'submission_intent' not in state:return
    name=state['submission_intent']['name']
    all_jobs=json.loads(remote.command(['oarstat','-u','-f','-J']))
    matches=[v for v in all_jobs.values() if v.get('name')==name]
    if len(matches)!=1:raise RuntimeError('Ambiguous submission '+name+'; inspect OAR manually. No duplicate submitted.')
    item=state.pop('submission_intent');item.update(state='reconciled',job_id=int(matches[0]['id']))
    state['jobs'].append(item);atomic_json(folder/'state.json',state)


def retrieve(remote,folder,state,rebuild=False):
    controls=folder/'remote_control';controls.mkdir(exist_ok=True)
    remote.rsync(state['control']+'/',controls)
    exists=remote.python("from pathlib import Path;import sys;print(int((Path(sys.argv[1])/'export/bundle.json').exists()))",state['remote_output']).strip()
    if exists!='1':return None
    incoming=ROOT/'imports'/state['run_id'];incoming.mkdir(parents=True,exist_ok=True)
    remote.rsync(state['remote_output']+'/export/',incoming)
    from cora.server.storage import import_bundle
    destination=import_bundle(incoming,ROOT/'outputs/server_runs')
    # Keep OAR setup/error logs alongside, not inside the immutable server payload.
    if rebuild:
        from cora.server.analysis import analyze
        analyze(destination,render=True)
    return destination


def monitor(identifier,watch=False,rebuild=True):
    folder=state_dir(identifier)
    with lock(folder/'controller.lock'):
        state=read_json(folder/'state.json');remote=Remote(state['config']);reconcile(remote,state,folder)
        while True:
            job=state['jobs'][-1]['job_id'];info=oar_state(remote,job)
            atomic_json(folder/('oar-'+str(job)+'.json'),info)
            status=info.get('state');print(f'{now()} job={job} state={status}',flush=True)
            if status in ('Terminated','Error','Cancelled'):
                settle_allocation(remote,state,state['jobs'][-1],info)
                root=retrieve(remote,folder,state,rebuild=False)
                raw=read_json(root/'status.json') if root else {'state':'setup_failed'}
                outcome=raw['state'];state['outcome']=outcome;atomic_json(folder/'state.json',state)
                if outcome=='completed':
                    if rebuild:
                        from cora.server.analysis import analyze
                        analyze(root,render=True)
                    print('Imported completed campaign: '+str(root),flush=True);return
                if watch and outcome=='interrupted' and len(state['jobs'])<state['config']['max_jobs']:
                    submit(remote,folder,state);continue
                if root and rebuild:
                    from cora.server.analysis import analyze
                    analyze(root,render=True)
                raise RuntimeError('Job ended with '+outcome+'; traces retrieved. Inspect controller logs before resubmission.')
            if not watch:return
            # A disconnected controller does not kill the OAR job. Re-run watch.
            time.sleep(state['config']['poll_seconds'])


def report_status(identifier):
    # Read-only: a running watcher owns the controller lock. Status must still
    # work, and must never reconcile or submit while another controller runs.
    state=read_json(state_dir(identifier)/'state.json')
    if state.get('submission_intent'):
        print(json.dumps({'submission_intent':state['submission_intent']},indent=2));return
    print(json.dumps(oar_state(Remote(state['config']),state['jobs'][-1]['job_id']),indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('doctor','pilot','main','watch','status','retrieve'))
    parser.add_argument('--config',default=str(ROOT/'configs/grid5000/rennes.json'))
    parser.add_argument('--run-id');parser.add_argument('--pilot');parser.add_argument('--storage-gib',type=float)
    parser.add_argument('--watch',action='store_true');parser.add_argument('--no-rebuild',action='store_true')
    args=parser.parse_args();config=checked_config(read_json(args.config))
    if args.command=='doctor':print(json.dumps(doctor(Remote(config)),indent=2));return
    if not args.run_id:parser.error('--run-id required')
    if args.command in ('pilot','main'):
        launch(config,args.run_id,args.command,args.pilot,args.storage_gib)
        if args.watch:monitor(args.run_id,True,not args.no_rebuild)
    elif args.command=='watch':monitor(args.run_id,True,not args.no_rebuild)
    elif args.command=='status':report_status(args.run_id)
    else:
        folder=state_dir(args.run_id)
        with lock(folder/'controller.lock'):
            state=read_json(folder/'state.json');print(retrieve(Remote(state['config']),folder,state,not args.no_rebuild))

if __name__=='__main__':main()

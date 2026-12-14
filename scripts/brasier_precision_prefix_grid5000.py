#!/usr/bin/env python3
"""One-shot, append-only BRASIER precision pilot with pilot-ledger accounting."""
from __future__ import annotations
import hashlib, json, re, subprocess, sys, tarfile, uuid
from pathlib import Path
from prospective_grid5000 import NANCY, quota, ledger, ssh, shellquote
ROOT=Path(__file__).resolve().parents[1]
LOCAL=ROOT/'outputs/brasier-precision-prefix-grid5000-20261205'
REMOTE='/home/jsoule/cora-brasier-precision-prefix-grid5000-20261205'
STATE=LOCAL/'state.json'

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def save(d):
    p=STATE.with_suffix('.tmp');p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');p.replace(STATE)
def call(args):return subprocess.run(args,check=True,text=True,capture_output=True)
def prepare():
    quota_result=quota(2*1024**3,5000)
    LOCAL.mkdir(parents=True,exist_ok=False)
    archive=LOCAL/'snapshot.tar.gz'
    items=['src/cora','third_party/JaxMARL/jaxmarl','third_party/brasier',
           'scripts/run_brasier_precision_prefix_pilot.py','scripts/brasier_precision_prefix_grid5000_job.sh',
           'pyproject.toml','requirements-lock.txt']
    def keep(info):
        return None if any(x in ('.git','__pycache__','.pytest_cache') for x in Path(info.name).parts) or info.name.endswith('.pyc') else info
    with tarfile.open(archive,'w:gz') as tar:
        for item in items:tar.add(ROOT/item,arcname=item,filter=keep)
    with tarfile.open(archive,'r:gz') as tar:
        source_hashes={x.name:hashlib.sha256(tar.extractfile(x).read()).hexdigest() for x in tar.getmembers() if x.isfile()}
    state={'stage':'prepared','snapshot_sha256':sha(archive),'source_hashes':source_hashes,
           'quota_before':quota_result,'pilot_contexts':{'forecast_day':list(range(68751000,68751004)),
           'open_season':list(range(68751004,68751008))},'prefixes':[256,1024,4096],
           'cores':8,'wall_seconds':14400,'pilot_core_hours_reserved':32,
           'purpose':'pre-fixed development pilot; excluded from calibration and assessment'}
    save(state);print(json.dumps({k:v for k,v in state.items() if k!='source_hashes'},indent=2))
def submit():
    d=json.loads(STATE.read_text())
    if d['stage']!='prepared' or sha(LOCAL/'snapshot.tar.gz')!=d['snapshot_sha256']:raise ValueError('Run not prepared or source changed')
    ssh(NANCY,f'mkdir {shellquote(REMOTE)} && mkdir {shellquote(REMOTE+"/snapshot")} {shellquote(REMOTE+"/control")} {shellquote(REMOTE+"/output")}')
    call(['rsync','-e','ssh -o BatchMode=yes -J g5k',str(LOCAL/'snapshot.tar.gz'),f'{NANCY}:{REMOTE}/snapshot.tar.gz'])
    if ssh(NANCY,'sha256sum '+shellquote(REMOTE+'/snapshot.tar.gz')).stdout.split()[0]!=d['snapshot_sha256']:raise ValueError('Transfer checksum differs')
    ssh(NANCY,'tar -xzf '+shellquote(REMOTE+'/snapshot.tar.gz')+' -C '+shellquote(REMOTE+'/snapshot'))
    identity='cora-brasier-precision-'+uuid.uuid4().hex[:12]
    d.update(stage='reserving',allocation_id=identity);save(d)
    d['ledger_reservation']=ledger('reserve',identity,stage='pilot',seconds=14400);d['stage']='submitting';save(d)
    command=' '.join(map(shellquote,['bash',REMOTE+'/snapshot/scripts/brasier_precision_prefix_grid5000_job.sh',REMOTE+'/snapshot',REMOTE+'/output']))
    q=f'oarsub -n {identity} -l host=1/core=8,walltime=04:00:00 -O {REMOTE}/control/stdout -E {REMOTE}/control/stderr {shellquote(command)}'
    result=ssh(NANCY,q,check=False);d.update(submission_stdout=result.stdout,submission_stderr=result.stderr)
    match=re.search(r'^OAR_JOB_ID=(\d+)\s*$',result.stdout,re.M)
    if result.returncode or not match:
        d['stage']='ambiguous_or_failed';save(d);raise RuntimeError('OAR submission ambiguous: manual reconciliation required; never resubmit blindly')
    d.update(stage='submitted',job_id=int(match.group(1)));save(d);print(json.dumps({'job_id':d['job_id'],'allocation_id':identity}))
def poll():
    d=json.loads(STATE.read_text())
    if 'job_id' not in d:raise ValueError('No unambiguous submitted job')
    j=json.loads(ssh(NANCY,f'oarstat -f -j {d["job_id"]} -J').stdout);j=j.get(str(d['job_id']),j)
    d['oar_state']=j.get('state');d['last_oar_status']=j
    if j.get('state') in ('Terminated','Error'):
        if 'ledger_settlement' not in d and j.get('start_time') and j.get('stop_time'):
            d['ledger_settlement']=ledger('finish',d['allocation_id'],elapsed=float(j['stop_time'])-float(j['start_time']));save(d)
        folder=LOCAL/'retrieved';folder.mkdir(exist_ok=True)
        call(['rsync','-a','-e','ssh -o BatchMode=yes -J g5k',f'{NANCY}:{REMOTE}/output/',str(folder)+'/'])
        (LOCAL/'control').mkdir(exist_ok=True)
        call(['rsync','-a','-e','ssh -o BatchMode=yes -J g5k',f'{NANCY}:{REMOTE}/control/',str(LOCAL/'control')+'/'])
        checks=[]
        for context,seeds in d['pilot_contexts'].items():
            for seed in seeds:
                unit=folder/'units'/str(seed)
                for n in d['prefixes']:
                    metadata=unit/f'prefix-{n}.json';array=unit/f'prefix-{n}.npz'
                    if metadata.exists() and array.exists():
                        report=json.loads(metadata.read_text()); checks.append({'seed':seed,'n':n,'sha256_ok':sha(array)==report['array_sha256']})
        d['verified_prefixes']=checks
        d['stage']='complete' if len(checks)==24 and all(x['sha256_ok'] for x in checks) and (folder/'control/complete').exists() else 'incomplete_retrieved'
        d['partial_outputs_retained']=True
    save(d);print(json.dumps({'stage':d['stage'],'oar_state':d.get('oar_state'),'prefixes_retrieved':len(d.get('verified_prefixes',[]))}))
if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1] not in ('prepare','submit','poll'):raise SystemExit('usage: ... prepare|submit|poll')
    globals()[sys.argv[1]]()

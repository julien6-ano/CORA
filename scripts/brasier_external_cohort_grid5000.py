#!/usr/bin/env python3
"""One-shot, ledger-accounted transport for the sealed BRASIER cohort."""
from __future__ import annotations
import hashlib,json,os,re,shutil,subprocess,sys,tarfile,uuid
from pathlib import Path
from prospective_grid5000 import NANCY,quota,ledger,remaining_final_budget,ssh,shellquote
ROOT=Path(__file__).resolve().parents[1]
SEAL=ROOT/'configs/brasier_external_cohort_v1_seal.json'
LOCAL=ROOT/'outputs/brasier-external-cohort-grid5000-20261205'
REMOTE='/home/jsoule/cora-brasier-external-cohort-grid5000-20261205'
STATE=LOCAL/'state.json'
SHARDS=10; WALL=6300; CORES=8


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(d):
    p=STATE.with_suffix('.tmp');p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');p.replace(STATE)
def call(args):return subprocess.run(args,check=True,text=True,capture_output=True)


def prepare():
    seal=json.loads(SEAL.read_text())
    for p,h in seal['sources_sha256'].items():
        if digest(ROOT/p)!=h:raise ValueError('Frozen source differs: '+p)
    available=remaining_final_budget(); required=SHARDS*CORES*WALL/3600
    if available<required+64:raise ValueError(f'Insufficient final ledger: {available}, need {required} + 64 JaxNav reserve')
    q=quota(3*1024**3,5000)
    LOCAL.mkdir(parents=True,exist_ok=False);(LOCAL/'shards').mkdir()
    shards=[[] for _ in range(SHARDS)]
    for context,seeds in seal['seeds'].items():
        if len(seeds)!=40:raise ValueError('Expected 40 scenes per context')
        for i,s in enumerate(seeds):shards[i//4].append((context,s))
    for i,units in enumerate(shards):
        if len(units)!=8:raise ValueError('Wrong shard size')
        (LOCAL/'shards'/f'{i}.txt').write_text(''.join(f'{c} {s}\n' for c,s in units))
    archive=LOCAL/'snapshot.tar.gz'
    items=['src/cora','third_party/JaxMARL/jaxmarl','third_party/brasier','scripts/run_brasier_external_cohort.py',
           'scripts/brasier_external_cohort_job.sh','scripts/replay_brasier_external_baselines.py',
           'scripts/analyze_brasier_external_cohort.py','scripts/run_decision_probe_campaign.py',
           'scripts/freeze_brasier_external_cohort.py','scripts/brasier_external_cohort_grid5000.py',
           'scripts/prospective_grid5000.py','scripts/freeze_decision_probe_plans.py',
           'configs/brasier_external_cohort_v1_seal.json','pyproject.toml','requirements-lock.txt']
    def keep(info):return None if any(x in ('.git','__pycache__','.pytest_cache') for x in Path(info.name).parts) or info.name.endswith('.pyc') else info
    with tarfile.open(archive,'w:gz') as tar:
        for item in items:tar.add(ROOT/item,arcname=item,filter=keep)
        for i in range(SHARDS):tar.add(LOCAL/'shards'/f'{i}.txt',arcname=f'inputs/shards/{i}.txt')
    with tarfile.open(archive,'r:gz') as tar:
        for path,h in seal['sources_sha256'].items():
            if hashlib.sha256(tar.extractfile(path).read()).hexdigest()!=h:raise ValueError('Snapshot seal mismatch: '+path)
    state={'stage':'prepared','snapshot_sha256':digest(archive),'seal_sha256':digest(SEAL),
           'ledger_available_at_prepare':available,'quota_before':q,'reserved_core_hours':required,
           'jax_reserved_core_hours_guard':64,'shards':SHARDS,'cores':CORES,'wall_seconds':WALL,'jobs':[]}
    save(state);print(json.dumps({k:v for k,v in state.items() if k!='quota_before'},indent=2))


def submit():
    state=json.loads(STATE.read_text());archive=LOCAL/'snapshot.tar.gz'
    if state['stage']!='prepared' or state['jobs'] or digest(archive)!=state['snapshot_sha256']:
        raise ValueError('Submission already attempted or frozen snapshot changed')
    if remaining_final_budget()<state['reserved_core_hours']:
        raise ValueError('Ledger changed; insufficient final core-hours before submission')
    ssh(NANCY,f'mkdir {shellquote(REMOTE)} && mkdir {shellquote(REMOTE+"/snapshot")} {shellquote(REMOTE+"/control")} {shellquote(REMOTE+"/outputs")}')
    call(['rsync','-e','ssh -o BatchMode=yes -J g5k',str(archive),f'{NANCY}:{REMOTE}/snapshot.tar.gz'])
    if ssh(NANCY,'sha256sum '+shellquote(REMOTE+'/snapshot.tar.gz')).stdout.split()[0]!=state['snapshot_sha256']:
        raise ValueError('Transfer checksum differs')
    ssh(NANCY,'tar -xzf '+shellquote(REMOTE+'/snapshot.tar.gz')+' -C '+shellquote(REMOTE+'/snapshot'))
    state['stage']='submitting';save(state)
    for i in range(SHARDS):
        identity='cora-external-bras-'+uuid.uuid4().hex[:12]
        e={'shard':i,'allocation_id':identity,'status':'reserving'};state['jobs'].append(e);save(state)
        e['ledger_reservation']=ledger('reserve',identity,stage='final',seconds=WALL);e['status']='submitting';save(state)
        root=REMOTE+'/snapshot'
        command=' '.join(map(shellquote,['bash',root+'/scripts/brasier_external_cohort_job.sh',root,
                  root+'/configs/brasier_external_cohort_v1_seal.json',root+f'/inputs/shards/{i}.txt',REMOTE+f'/outputs/{i}']))
        q=(f'oarsub -n {identity} -l host=1/core=8,walltime=01:45:00 '
           f'-O {REMOTE}/control/{i}.stdout -E {REMOTE}/control/{i}.stderr {shellquote(command)}')
        result=ssh(NANCY,q,check=False);e.update(submission_stdout=result.stdout,submission_stderr=result.stderr)
        match=re.search(r'^OAR_JOB_ID=(\d+)\s*$',result.stdout,re.M)
        if result.returncode or not match:
            e['status']='ambiguous_or_failed';state['stage']='submission_incomplete';save(state)
            raise RuntimeError('Submission ambiguous, reconcile before any retry')
        e.update(status='submitted',job_id=int(match.group(1)));save(state);print('shard',i,'OAR',e['job_id'],flush=True)
    state['stage']='submitted';save(state)


def verify_shard(folder,shard,state):
    units=[line.split() for line in (LOCAL/'shards'/f'{shard}.txt').read_text().splitlines()]
    actual={p.name for p in (folder/'units').iterdir() if p.is_dir()}
    if actual!={s for _,s in units}:raise ValueError('Unexpected unit set')
    for context,seed in units:
        unit=folder/'units'/seed;m=json.loads((unit/'manifest.json').read_text())
        if (m['status']!='complete' or m['context']!=context or m['seed']!=int(seed) or
            m['protocol_sha256']!=state['seal_sha256'] or m['bank_sha256']!=digest(unit/'banks.npz')):
            raise ValueError('Invalid unit '+seed)


def poll():
    state=json.loads(STATE.read_text())
    if state['stage'] not in ('submitted','submitting','monitoring','submission_incomplete','failed','complete','needs_reconciliation'):
        raise ValueError('No unambiguous submission')
    state['stage']='monitoring';save(state)
    for e in state['jobs']:
        if 'job_id' not in e or (e['status'] in ('retrieved','failed_retrieved') and 'ledger_settlement' in e):continue
        info=json.loads(ssh(NANCY,f'oarstat -f -j {e["job_id"]} -J').stdout);info=info.get(str(e['job_id']),info)
        e['oar_state']=info.get('state');e['last_oar_status']=info
        if e['oar_state'] in ('Terminated','Error'):
            if 'ledger_settlement' not in e and info.get('start_time') and info.get('stop_time'):
                e['ledger_settlement']=ledger('finish',e['allocation_id'],elapsed=float(info['stop_time'])-float(info['start_time']));save(state)
            folder=LOCAL/'retrieved'/str(e['shard']);folder.mkdir(parents=True,exist_ok=True)
            exists=ssh(NANCY,'test -d '+shellquote(REMOTE+f'/outputs/{e["shard"]}'),check=False)
            if exists.returncode==0:call(['rsync','-a','-e','ssh -o BatchMode=yes -J g5k',f'{NANCY}:{REMOTE}/outputs/{e["shard"]}/',str(folder)+'/'])
            elif exists.returncode!=1:raise RuntimeError('Cannot establish remote output state')
            for ext in ('stdout','stderr'):
                log=REMOTE+f'/control/{e["shard"]}.{ext}'
                present=ssh(NANCY,'test -f '+shellquote(log),check=False)
                if present.returncode==0:call(['rsync','-a','-e','ssh -o BatchMode=yes -J g5k',f'{NANCY}:{log}',str(folder/f'oar.{ext}')])
                elif present.returncode!=1:raise RuntimeError('Cannot establish remote log state')
            ok=e['oar_state']=='Terminated' and info.get('exit_code')==0 and (folder/'control/complete').exists()
            if ok:
                try:verify_shard(folder,e['shard'],state)
                except (KeyError,ValueError,OSError) as exc:ok=False;e['verification_error']=str(exc)
            e['status']='retrieved' if ok else 'failed_retrieved';save(state)
    statuses=[e['status'] for e in state['jobs']]
    if len(statuses)<SHARDS or any('job_id' not in e for e in state['jobs']):state['stage']='submission_incomplete'
    elif all(s in ('retrieved','failed_retrieved') for s in statuses):
        if any('ledger_settlement' not in e for e in state['jobs']):state['stage']='needs_reconciliation'
        elif 'failed_retrieved' in statuses:state['stage']='failed'
        else:
            merged=LOCAL/'merged_units';merged.mkdir(exist_ok=True)
            for e in state['jobs']:
                for unit in (LOCAL/'retrieved'/str(e['shard'])/'units').iterdir():
                    link=merged/unit.name
                    if not link.exists():link.symlink_to(unit.resolve(),target_is_directory=True)
            from analyze_brasier_external_cohort import audit
            state['cohort_audit']=audit(SEAL,merged);state['stage']='complete'
    save(state);print(json.dumps({'stage':state['stage'],'jobs':[{k:v for k,v in e.items() if k in ('shard','job_id','status','oar_state')} for e in state['jobs']]},indent=2))


if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1] not in ('prepare','submit','poll'):raise SystemExit('usage: ... prepare|submit|poll')
    globals()[sys.argv[1]]()

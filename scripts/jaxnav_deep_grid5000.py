"""One-shot, ledger-accounted transport of a sealed decision-design campaign.

Usage: prepare SEAL; submit; poll. The run is append-only. A failed or
ambiguous submission is never retried automatically. Poll records OAR state,
settles completed allocations, and retrieves their partial or complete data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import uuid

if __package__:
    from .prospective_grid5000 import ledger, quota, remaining_final_budget, ssh, NANCY, shellquote
else:
    from prospective_grid5000 import ledger, quota, remaining_final_budget, ssh, NANCY, shellquote

ROOT = Path(__file__).resolve().parents[1]
PHASE = __import__('os').environ.get('CORA_JAX_DEEP_PHASE', '')
if PHASE not in ('calibration', 'final'): raise ValueError('Set CORA_JAX_DEEP_PHASE to calibration or final')
LOCAL = ROOT/('outputs/jaxnav-deep-'+PHASE+'-20261205')
REMOTE = '/home/jsoule/cora-jaxnav-deep-'+PHASE+'-20261205'
STATE = LOCAL/'state.json'
CORES = 8
WALL_SECONDS = 3600
SHARDS = 8


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def run(args):
    return subprocess.run(args, check=True, text=True, capture_output=True)


def prepare(seal_path):
    seal_path = Path(seal_path).resolve()
    if not seal_path.is_relative_to(ROOT):
        raise ValueError('Seal must be inside the repository')
    seal = json.loads(seal_path.read_text())
    seeds = seal.get('assessment_seeds', [])
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError('Seal must list unique assessment seeds')
    domain_seeds = seal.get('assessment_seeds_by_domain')
    if (not isinstance(domain_seeds, dict) or set(domain_seeds) != {'jaxnav'} or
            any(not isinstance(v, list) or not v or v != seeds[:len(v)] for v in domain_seeds.values())):
        raise ValueError('Seal must fix nonempty per-domain seed prefixes')
    counts = {domain: len(values) for domain, values in domain_seeds.items()}
    if __package__:
        from .run_decision_probe_campaign import source_hashes
    else:
        from run_decision_probe_campaign import source_hashes
    if source_hashes() != seal['source_hashes']:
        raise ValueError('Current scientific sources differ from the sealed experiment')
    plan_path = ROOT/seal['protocol']
    if sha(plan_path) != seal['protocol_sha256']:
        raise ValueError('Frozen decision plan changed')
    if (sha(ROOT/'scripts/report_decision_probe_campaign.py') != seal['analysis_sha256'] or
            sha(ROOT/'scripts/freeze_decision_probe_assessment.py') != seal['freezer_sha256']):
        raise ValueError('Frozen analysis or assessment-freezing code changed')
    required = SHARDS * CORES * WALL_SECONDS/3600
    available = remaining_final_budget()
    if available < required:
        raise ValueError(f'Ledger has {available:.2f} core-hours, less than {required:.2f} reserved')
    quota_result = quota(3*1024**3, 10000)
    LOCAL.mkdir(parents=True, exist_ok=False)
    (LOCAL/'shards').mkdir()
    shard_units = [[] for _ in range(SHARDS)]
    # Pair the explicitly sealed domain prefixes; distribute heavy BRASIER
    # units across shards without changing their order or selection.
    for i, seed in enumerate(seeds):
        for domain in ('jaxnav',):
            if i < counts[domain]:
                shard_units[i % SHARDS].append((domain, seed))
    for i, units in enumerate(shard_units):
        (LOCAL/'shards'/f'{i}.txt').write_text(''.join(f'{d} {s}\n' for d,s in units))
    archive = LOCAL/'snapshot.tar.gz'
    items = ['src/cora', 'third_party/JaxMARL/jaxmarl', 'third_party/brasier',
             'scripts/generate_icaps_conditioned_values.py', 'scripts/run_decision_probe_campaign.py',
             'scripts/run_jaxnav_probe_rollouts.py', 'scripts/freeze_decision_probe_execution.py',
             'scripts/report_decision_probe_campaign.py', 'scripts/freeze_decision_probe_assessment.py',
             'scripts/decision_probe_grid5000_job.sh', 'pyproject.toml', 'requirements-lock.txt',
             'configs/decision_probe_plans_v2.json',
             str(plan_path.relative_to(ROOT)), str(seal_path.relative_to(ROOT))]
    def keep(info):
        return None if any(x in ('.git','__pycache__','.pytest_cache') for x in Path(info.name).parts) or info.name.endswith('.pyc') else info
    with tarfile.open(archive, 'w:gz') as tar:
        for item in dict.fromkeys(items):
            tar.add(ROOT/item, arcname=item, filter=keep)
        for i in range(SHARDS):
            tar.add(LOCAL/'shards'/f'{i}.txt', arcname=f'inputs/shards/{i}.txt')
    with tarfile.open(archive, 'r:gz') as tar:
        for path, digest in seal['source_hashes'].items():
            f = tar.extractfile(path)
            if f is None or hashlib.sha256(f.read()).hexdigest() != digest:
                raise ValueError('Snapshot does not match seal: '+path)
    state = {'stage':'prepared','snapshot_sha256':sha(archive),'seal':str(seal_path.relative_to(ROOT)),
             'seal_sha256':sha(seal_path),'protocol_sha256':seal['protocol_sha256'],
             'seeds':seeds,'domain_counts':counts,'shards':SHARDS,'cores':CORES,'wall_seconds':WALL_SECONDS,
             'ledger_available_at_prepare':available,'quota':quota_result,'jobs':[]}
    save(STATE,state)
    print(json.dumps({'snapshot_sha256':state['snapshot_sha256'],'assessment_scenes':len(seeds),
                      'units':sum(counts.values()),'domain_counts':counts,'reserved_core_hours':required},indent=2))


def submit():
    state = json.loads(STATE.read_text())
    if state['stage'] != 'prepared' or state['jobs']:
        raise ValueError('Run already submitted or submission is ambiguous')
    archive = LOCAL/'snapshot.tar.gz'
    if sha(archive) != state['snapshot_sha256']:
        raise ValueError('Snapshot changed after preparation')
    ssh(NANCY, f'mkdir {shellquote(REMOTE)} && mkdir {shellquote(REMOTE+"/snapshot")} {shellquote(REMOTE+"/control")} {shellquote(REMOTE+"/outputs")}')
    run(['rsync','-e','ssh -o BatchMode=yes -J g5k',str(archive),f'{NANCY}:{REMOTE}/snapshot.tar.gz'])
    remote_sha = ssh(NANCY, 'sha256sum '+shellquote(REMOTE+'/snapshot.tar.gz')).stdout.split()[0]
    if remote_sha != state['snapshot_sha256']:
        raise ValueError('Snapshot transfer checksum failed')
    ssh(NANCY, 'tar -xzf '+shellquote(REMOTE+'/snapshot.tar.gz')+' -C '+shellquote(REMOTE+'/snapshot'))
    state['stage']='submitting'; save(STATE,state)
    for i in range(SHARDS):
        identity = 'cora-jaxdeep-'+uuid.uuid4().hex[:16]
        entry = {'shard':i,'allocation_id':identity,'status':'reserving'}
        state['jobs'].append(entry);save(STATE,state)
        entry['ledger_reservation'] = ledger('reserve', identity, stage='final', seconds=WALL_SECONDS)
        entry['status']='submitting';save(STATE,state)
        root=REMOTE+'/snapshot'
        command = ' '.join(map(shellquote, ['bash',root+'/scripts/decision_probe_grid5000_job.sh',root,
            root+'/'+state['seal'],root+f'/inputs/shards/{i}.txt',REMOTE+f'/outputs/{i}']))
        job = (f'oarsub -n {identity} -l host=1/core=8,walltime=01:00:00 '
               f'-O {REMOTE}/control/{i}.stdout -E {REMOTE}/control/{i}.stderr {shellquote(command)}')
        submitted = ssh(NANCY, job, check=False)
        entry['submission_stdout']=submitted.stdout;entry['submission_stderr']=submitted.stderr
        match=re.search(r'^OAR_JOB_ID=(\d+)\s*$',submitted.stdout,re.M)
        if submitted.returncode or not match:
            entry['status']='ambiguous_or_failed';save(STATE,state)
            raise RuntimeError(f'Shard {i} submission failed or ambiguous; manual reconciliation required')
        entry.update(status='submitted',job_id=int(match.group(1)));save(STATE,state)
        print(f'shard {i}: OAR {entry["job_id"]}',flush=True)
    state['stage']='submitted';save(STATE,state)


def poll():
    state=json.loads(STATE.read_text())
    if state['stage'] not in ('submitting','submitted','monitoring','submission_incomplete',
                              'needs_reconciliation','complete','failed'):
        raise ValueError('No submission has been attempted')
    state['stage']='monitoring';save(STATE,state)
    for entry in state['jobs']:
        # A failed/ambiguous oarsub may have created a job despite not yielding
        # its ID. Never retry or release the reservation automatically.
        if 'job_id' not in entry:
            continue
        if entry['status'] in ('retrieved','failed_retrieved') and 'ledger_settlement' in entry:
            continue
        info=json.loads(ssh(NANCY, f'oarstat -f -j {entry["job_id"]} -J').stdout)
        info=info.get(str(entry['job_id']),info)
        entry['oar_state']=info.get('state');entry['last_oar_status']=info
        if info.get('state') in ('Terminated','Error'):
            if 'ledger_settlement' not in entry and info.get('start_time') and info.get('stop_time'):
                entry['ledger_settlement']=ledger('finish',entry['allocation_id'],
                    elapsed=float(info['stop_time'])-float(info['start_time']))
                save(STATE,state)
            if entry['status'] not in ('retrieved','failed_retrieved'):
                folder=LOCAL/'retrieved'/str(entry['shard']);folder.mkdir(parents=True,exist_ok=True)
                found=ssh(NANCY,'test -d '+shellquote(REMOTE+f'/outputs/{entry["shard"]}'),check=False)
                if found.returncode == 0:
                    run(['rsync','-a','-e','ssh -o BatchMode=yes -J g5k',
                         f'{NANCY}:{REMOTE}/outputs/{entry["shard"]}/',str(folder)+'/'])
                elif found.returncode != 1:
                    raise RuntimeError('Cannot determine whether remote output exists; retry poll')
                # OAR can fail before the job creates its unit directory. Keep
                # scheduler stdout/stderr separately, including on failure.
                for suffix in ('stdout','stderr'):
                    remote_log = REMOTE+f'/control/{entry["shard"]}.{suffix}'
                    log_exists = ssh(NANCY,'test -f '+shellquote(remote_log),check=False)
                    if log_exists.returncode == 0:
                        run(['rsync','-a','-e','ssh -o BatchMode=yes -J g5k',
                             f'{NANCY}:{remote_log}',str(folder/f'oar.{suffix}')])
                    elif log_exists.returncode != 1:
                        raise RuntimeError('Cannot determine whether OAR log exists; retry poll')
                ok=info.get('state')=='Terminated' and info.get('exit_code')==0 and (folder/'control/shard.complete').is_file()
                if ok:
                    try:
                        verify_shard(folder, entry['shard'], state)
                    except (ValueError, KeyError, OSError) as exc:
                        ok=False;entry['verification_error']=str(exc)
                entry['status']='retrieved' if ok else 'failed_retrieved'
        save(STATE,state)
    statuses=[x['status'] for x in state['jobs']]
    if len(statuses)<SHARDS or any('job_id' not in x for x in state['jobs']):
        state['stage']='submission_incomplete'
    elif all(s in ('retrieved','failed_retrieved') for s in statuses):
        if any('ledger_settlement' not in x for x in state['jobs']):
            state['stage']='needs_reconciliation'
        else:
            state['stage']='failed' if 'failed_retrieved' in statuses else 'complete'
    save(STATE,state)
    print(json.dumps({'stage':state['stage'],'jobs':[{k:v for k,v in x.items() if k in ('shard','job_id','status','oar_state')} for x in state['jobs']]},indent=2))


def verify_shard(folder, shard, state):
    expected = [line.split() for line in (LOCAL/'shards'/f'{shard}.txt').read_text().splitlines()]
    actual = sorted(p.name for p in (folder/'units').iterdir() if p.is_dir())
    if actual != sorted(f'{d}-{s}' for d,s in expected):
        raise ValueError('Retrieved units differ from frozen shard')
    for domain, seed in expected:
        unit = folder/'units'/f'{domain}-{seed}'
        status = json.loads((unit/'status.json').read_text())
        manifest = json.loads((unit/'manifest.json').read_text())
        if (status['status'] != 'complete' or status['domain'] != domain or
            status['seed'] != int(seed) or status['stage'] != 'assessment' or
            status['seal_sha256'] != state['seal_sha256'] or
            status['protocol_sha256'] != state['protocol_sha256']):
            raise ValueError('A retrieved unit has wrong identity, seal or status')
        files = manifest['files']
        if not isinstance(files, dict):
            raise ValueError('Invalid unit artifact manifest')
        required = ({'results.json', 'native.log', 'physical_probes.npz'} if domain == 'jaxnav'
                    else {'results.json', 'forecast_day_banks.npz', 'open_season_banks.npz'})
        if not required.issubset(files):
            raise ValueError('Missing required unit artifacts in manifest')
        recorded = {str(p.relative_to(unit)) for p in unit.rglob('*')
                    if p.is_file() and p.name not in ('status.json', 'manifest.json')}
        if recorded != set(files):
            raise ValueError('Manifest does not describe exactly the retrieved unit files')
        for name, digest in files.items():
            path = (unit/name).resolve()
            if not path.is_relative_to(unit.resolve()) or not path.is_file() or sha(path) != digest:
                raise ValueError('Missing or changed retrieved artifact: '+name)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','submit','poll']);p.add_argument('--seal')
    a=p.parse_args()
    if a.action=='prepare':
        if not a.seal:p.error('prepare requires --seal')
        prepare(a.seal)
    elif a.action=='submit':submit()
    else:poll()

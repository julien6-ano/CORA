#!/usr/bin/env python3
"""One-shot, post-incident BRASIER recovery and analysis; no scheduler mutations.

Do not start before this script is reviewed/frozen. A successful replay audit is
required before any performance analysis. Failed steps are never retried here.
"""
from __future__ import annotations
import argparse, hashlib, json, os, re, shutil, subprocess, sys, tarfile, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/home/jsoule/Documents/CORA')
RUN = ROOT / 'outputs/brasier-external-cohort-grid5000-20261205'
REPLAY = ROOT / 'outputs/brasier-external-replay-frozen-unit-20261205'
CONTROL = ROOT / 'outputs/brasier-external-recovery-orchestrator-20261205'
RECOVERY = ROOT / 'outputs/brasier-external-reconstructed-20261205'
REPAIR = ROOT / 'scripts/repair_brasier_external_manifests.py'
AUDITOR = ROOT / 'scripts/audit_brasier_failed_replay.py'
ADDENDUM = ROOT / 'configs/brasier_external_cohort_zhu256_addendum_v2.json'
SECONDARY = ROOT / 'scripts/analyze_brasier_zhu256_secondary_v2.py'
BASE_REPORT = ROOT / 'scripts/summarize_brasier_external_cohort.py'
INCIDENT_REPORT = ROOT / 'scripts/summarize_brasier_incident_recovery.py'
OLS_REPORT = ROOT / 'scripts/summarize_brasier_common_observation_ols.py'
OLS_ARCHIVE = ROOT / 'outputs/brasier-external-common-ols-20261205/addendum-snapshot.tar.gz'
PYTHON = ROOT / '.venv/bin/python'
SNAP = REPLAY / 'snapshot'
PROTOCOL = SNAP / 'configs/brasier_external_cohort_v1_seal.json'
PYTHON_HASHES = {
    REPAIR: '47a5532646f659983e58e677c25911afac424aa2f0c173f060500104d3eaad7d',
    AUDITOR: '5e8d126cfab6adca2d9864dccdea29debff3424b3b863145756e2d9ef62a1147',
    ADDENDUM: '2231eb392ec23179acb3148f436877ec166aa6fafb716e82c87ba0342c9e0300',
    SECONDARY: '1c08c3e1548ec5194d9a1762425a50eb92c6991c71b9b6bdf6e6653b1d235df0',
    BASE_REPORT: '12806b7dcfb5fe73aac7533c4983cd87127d99d78f7b243d9a1b505633f8dffd',
    INCIDENT_REPORT: '380ca28820486b7a6644f0153788a2afe0a2fa75261edfd26482fb85e31a31cc',
    OLS_REPORT: 'fd142a75f144a347b58aaf38ac1966e9c79c53b57a9bb139bafd9666626bcd30',
    OLS_ARCHIVE: '366ebb973932c3f3aab54c04d50e7957d83eff924c1a4c33e9a8dfe584e4f110',
}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def jsonfile(path):
    return json.loads(Path(path).read_text())


def verify_pins():
    for path, expected in PYTHON_HASHES.items():
        need(digest(path) == expected, f'Pinned post-incident source mismatch: {path}')
    state = jsonfile(RUN / 'state.json')
    need(digest(RUN / 'snapshot.tar.gz') == state['snapshot_sha256'], 'Source archive mismatch')
    need(digest(PROTOCOL) == state['seal_sha256'], 'Extracted protocol mismatch')
    proto = jsonfile(PROTOCOL)
    need(proto['stage'] == 'sealed before new data', 'Invalid protocol')
    need(int(REPLAY.joinpath('selected_seed.txt').read_text().strip()) == proto['seeds']['forecast_day'][0],
         'Replay seed is not the first prespecified forecast territory')
    addendum = jsonfile(ADDENDUM)
    need(addendum['main_protocol_sha256'] == state['seal_sha256']
         and addendum['stage'] == 'after submission, before inspecting final data', 'Invalid secondary addendum')
    return state, proto


def marker(name):
    with (CONTROL / (name + '.started')).open('x') as f:
        f.write(datetime.now(timezone.utc).isoformat() + '\n')


def run_once(name, cmd, env=None):
    marker(name)
    start = time.monotonic()
    with (CONTROL / (name + '.stdout')).open('x') as out, (CONTROL / (name + '.stderr')).open('x') as err:
        result = subprocess.run([str(x) for x in cmd], stdout=out, stderr=err, env=env, check=False)
    (CONTROL / (name + '.timing.json')).write_text(json.dumps({
        'elapsed_seconds':time.monotonic()-start,'returncode':result.returncode,
        'scope':'local wall time; excludes simulation and data acquisition'},indent=2)+'\n')
    need(result.returncode == 0, f'{name} failed with {result.returncode}; outputs and marker retained, no automatic retry')
    (CONTROL / (name + '.passed')).write_text(datetime.now(timezone.utc).isoformat() + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dry-run', action='store_true', help='Verify pins and print dependencies; do not write files or analyze data')
    p.add_argument('--timeout-seconds', type=int, default=18*3600)
    a = p.parse_args()
    need(a.timeout_seconds > 0, 'Positive timeout required')
    state, proto = verify_pins()
    if a.dry_run:
        print(json.dumps({'mode':'dry-run; no recovery, audit, decisions or results inspected',
            'stage':state['stage'],'jobs':len(state['jobs']),'seed':proto['seeds']['forecast_day'][0],
            'run':str(RUN),'snapshot_root':str(SNAP),'replay':str(REPLAY),'recovery':str(RECOVERY),
            'orchestration_outputs':str(CONTROL),'archive_sha256':state['snapshot_sha256'],
            'protocol_sha256':state['seal_sha256'], 'pins_verified':True},indent=2))
        return
    need(not CONTROL.exists() and not RECOVERY.exists(), 'Prior attempt/output exists; refusing an automatic retry')
    CONTROL.mkdir(parents=True, exist_ok=False)
    marker('orchestration')
    (CONTROL / 'orchestrator.sha256').write_text(digest(__file__)+'\n')
    deadline = time.monotonic() + a.timeout_seconds
    while True:
        state = jsonfile(RUN / 'state.json')
        if state['stage'] in ('failed','complete','submission_incomplete','needs_reconciliation'):
            break
        need(time.monotonic() < deadline, 'Timed out waiting for watcher; no recovery performed')
        r = subprocess.run(['systemctl','--user','is-active','--quiet','cora-brasier-external-watch-20261205.service'],check=False)
        need(r.returncode == 0, 'Watcher inactive before terminal state; no recovery performed')
        time.sleep(30)
    need(state['stage'] == 'failed', 'Expected failed cohort; do not recover another terminal state')
    state, proto = verify_pins()
    need(state['stage'] == 'failed', 'State changed while verifying pins')
    run_once('01-reconstruct', [PYTHON, REPAIR, '--run', RUN, '--snapshot-root', SNAP, '--output', RECOVERY])
    provenance = jsonfile(RECOVERY / 'recovery_provenance.json')
    need(provenance['count'] == 80 and provenance['protocol_sha256'] == state['seal_sha256']
         and provenance['recovery_script_sha256'] == PYTHON_HASHES[REPAIR], 'Recovery provenance mismatch')

    # Replay may finish later than the ten OAR jobs. Wait for its actual exit;
    # this worker is expected to fail after producing the independent NPZ.
    while True:
        status = subprocess.run(['systemctl','--user','show','cora-brasier-external-replay-unit-20261205.service',
                                 '--property=ActiveState','--property=ExecMainStatus'],capture_output=True,text=True,check=True)
        fields = dict(line.split('=',1) for line in status.stdout.splitlines() if '=' in line)
        if fields.get('ActiveState') not in ('active','activating','reloading'):
            break
        need(time.monotonic() < deadline, 'Timed out waiting for prespecified replay')
        time.sleep(30)
    need(fields.get('ActiveState') == 'failed' and fields.get('ExecMainStatus') == '1',
         'Replay did not terminate with expected worker failure')
    seed = int((REPLAY / 'selected_seed.txt').read_text().strip())
    need(seed == proto['seeds']['forecast_day'][0], 'Prespecified replay seed changed')
    rec = jsonfile(RECOVERY / 'units' / str(seed) / 'manifest.json')
    need(rec['seed'] == seed and rec['context'] == 'forecast_day', 'Recovered replay identity mismatch')
    raw_dir = Path(rec['recovery']['raw_bank_path']).parent
    original_stderr = RUN / 'retrieved' / str(rec['recovery']['original_shard']) / 'control' / f'{seed}.stderr'
    replay_stderr = REPLAY / 'stderr.log'
    resource_text = (REPLAY / 'resources.txt').read_text()
    need(re.search(rf'--context forecast_day --seed {seed}(?:\s|$)', resource_text) is not None
         and re.search(r'^\s*Exit status: 1\s*$', resource_text, re.M), 'Replay command or exit status does not match seed')
    need(digest(raw_dir / 'banks.npz') == rec['bank_sha256'], 'Recovered source bank changed')
    audit = CONTROL / 'replay-audit.json'
    run_once('02-replay-audit', [PYTHON, AUDITOR, '--replay', REPLAY/'unit', '--original', raw_dir,
        '--replay-stderr', replay_stderr, '--original-stderr', original_stderr,
        '--snapshot', RUN/'snapshot.tar.gz', '--expected-snapshot', state['snapshot_sha256'], '--output', audit])
    checked = jsonfile(audit)
    need(checked['status'] == 'pass' and checked['snapshot_sha256'] == state['snapshot_sha256']
         and checked['tolerance'] <= 1e-6 and checked['checks'] and all(checked['checks'].values())
         and checked['original_bank_sha256_post_error'] == digest(raw_dir/'banks.npz') == rec['bank_sha256']
         and checked['replay_bank_sha256_post_error'] == digest(REPLAY/'unit/banks.npz')
         and checked['replay_stderr_sha256'] == digest(replay_stderr)
         and checked['original_stderr_sha256'] == digest(original_stderr), 'Independent replay audit is invalid or stale')
    (CONTROL/'replay-identity.json').write_text(json.dumps({'seed':seed,'context':'forecast_day',
        'selected_seed_file_sha256':digest(REPLAY/'selected_seed.txt'),'audit_sha256':digest(audit),
        'note':'Replay audit pass does not mean either OAR worker succeeded.'},indent=2)+'\n')

    # Create an isolated working copy of the exact snapshot for the post-submission
    # addendum. The frozen original stays untouched; its scientific files and the
    # added analyzer are hash-checked before either analysis runs.
    stage = CONTROL/'analysis-source'
    shutil.copytree(SNAP, stage, symlinks=False)
    for rel, expected in proto['sources_sha256'].items():
        path = (stage/rel).resolve(strict=True)
        need(path.is_relative_to(stage) and digest(path)==expected, f'Staged frozen source mismatch: {rel}')
    need(digest(stage/'configs/brasier_external_cohort_v1_seal.json') == state['seal_sha256'], 'Staged protocol mismatch')
    addendum = jsonfile(ADDENDUM)
    sec_target = stage/'scripts/analyze_brasier_zhu256_secondary_v2.py'
    need(not sec_target.exists() or digest(sec_target)==PYTHON_HASHES[SECONDARY], 'Unexpected staged secondary analyzer')
    if not sec_target.exists(): shutil.copyfile(SECONDARY,sec_target)
    add_target = stage/'configs/brasier_external_cohort_zhu256_addendum_v2.json'
    need(not add_target.exists() or digest(add_target)==PYTHON_HASHES[ADDENDUM], 'Unexpected staged addendum')
    if not add_target.exists(): shutil.copyfile(ADDENDUM,add_target)
    for rel, expected in addendum['source_sha256'].items():
        need(digest(stage/rel)==expected, f'Secondary addendum source mismatch: {rel}')
    # OLS has a separately sealed post-submission snapshot. Extract exactly the
    # three named files to the isolated copy; no simulation or method changes.
    ols_members = ['scripts/analyze_brasier_common_observation_ols.py',
                   'tests/test_brasier_common_observation_ols.py',
                   'configs/brasier_external_same_observation_ols_addendum.json']
    with tarfile.open(OLS_ARCHIVE, 'r:gz') as archive:
        for rel in ols_members:
            member = archive.getmember(rel)
            need(member.isfile(), f'Unexpected OLS archive member: {rel}')
            target = stage / rel
            data = archive.extractfile(member).read()
            if target.exists():
                need(target.is_file() and target.read_bytes() == data, f'Unexpected existing OLS source: {rel}')
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(data)
    ols_addendum = stage / 'configs/brasier_external_same_observation_ols_addendum.json'
    need(digest(ols_addendum) == 'd7920b26ecd6694d7a19148ef2fbe998f97335924f4dc3765fb0d6f8316196de',
         'OLS addendum mismatch')
    ols_spec = jsonfile(ols_addendum)
    need(ols_spec['stage'] == 'after submission, before inspecting final data'
         and ols_spec['primary_protocol_sha256'] == state['seal_sha256'], 'Invalid OLS addendum')
    for rel, expected in ols_spec['sources_sha256'].items():
        need(digest(stage / rel) == expected, f'OLS addendum source mismatch: {rel}')
    env = os.environ.copy()
    env.update({'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
                'JAX_PLATFORMS':'cpu','XLA_PYTHON_CLIENT_PREALLOCATE':'false','PYTHONDONTWRITEBYTECODE':'1',
                'XLA_FLAGS':'--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1',
                'PYTHONPATH':':'.join(map(str,[stage/'src',stage/'scripts',stage/'third_party/JaxMARL',stage/'third_party/brasier/src']))})
    staged_protocol = stage/'configs/brasier_external_cohort_v1_seal.json'
    run_once('03-primary-analysis', [PYTHON,stage/'scripts/analyze_brasier_external_cohort.py',
        '--protocol',staged_protocol,'--input',RECOVERY/'units','--output',CONTROL/'analysis-primary'],env)
    run_once('04-secondary-analysis', [PYTHON,sec_target,'--addendum',add_target,
        '--protocol',staged_protocol,'--input',RECOVERY/'units','--output',CONTROL/'analysis-zhu256'],env)
    run_once('05-ols-same-observations', [PYTHON,stage/'scripts/analyze_brasier_common_observation_ols.py',
        '--addendum',ols_addendum,'--protocol',staged_protocol,'--input',RECOVERY/'units',
        '--output',CONTROL/'analysis-common-observations'],env)
    report_env = os.environ.copy()
    report_env['PYTHONPATH'] = str(ROOT/'scripts')
    run_once('06-incident-report', [PYTHON,INCIDENT_REPORT,
        '--primary',CONTROL/'analysis-primary/results.json',
        '--secondary',CONTROL/'analysis-zhu256/results.json', '--replay',audit,
        '--recovery',RECOVERY/'recovery_provenance.json',
        '--ols',CONTROL/'analysis-common-observations/results.json',
        '--ols-timing',CONTROL/'05-ols-same-observations.timing.json',
        '--output',CONTROL/'rapport.md'],report_env)
    (CONTROL/'complete').write_text('Analyses completed after metadata reconstruction and replay audit; original OAR jobs remain failed.\n')
    print('Completed recovered analyses; original scheduler failures remain unchanged.',flush=True)


if __name__ == '__main__':
    main()

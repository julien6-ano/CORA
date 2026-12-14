"""Persistent, read/retrieve-only monitor for the nine frozen final shards.

No allocation, resubmission or cancellation is performed. A terminal failure
is retained and prevents merging; other shards are still monitored. A lock
prevents concurrent monitors on the same local workspace.
"""
from __future__ import annotations

import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

import check_prospective_node as node_check
import prospective_grid5000 as transport

ROOT = Path(__file__).resolve().parents[1]
RUNS = [f'cora-prospective-final-20261205-s{i}' for i in range(9)]
MONITOR = ROOT / 'outputs/prospective_grid5000/final-20261205-monitor'
PILOT_NODE = ROOT / 'outputs/prospective_grid5000/cora-prospective-pilot64-20261205-a/remote/control/node.json'
TERMINAL = {'Terminated', 'Error'}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def log(event, **details):
    with (MONITOR / 'journal.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'utc': now(), 'event': event, **details}, sort_keys=True) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def save_status(data):
    data['updated_utc'] = now()
    tmp = MONITOR / 'status.json.tmp'
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, MONITOR / 'status.json')


def poll_one(run_id, expected_node):
    """Refresh OAR status; retrieve terminal jobs without launching anything."""
    folder = ROOT / 'outputs/prospective_grid5000' / run_id
    transport.status(run_id)
    info = json.loads((folder / 'oar-status.json').read_text())
    state = info.get('state')
    result = {'job_id': info.get('id'), 'state': state, 'exit_code': info.get('exit_code')}
    if state not in TERMINAL:
        return result
    # Even failures retain control logs and any partial scientific output.
    transport.status(run_id, retrieve=True)
    verification_file = folder / 'retrieval-verification.json'
    verification = json.loads(verification_file.read_text()) if verification_file.exists() else {'status': 'incomplete'}
    result['verification'] = verification
    current_node_file = folder / 'remote/control/node.json'
    if current_node_file.exists():
        result['node_version_differences'] = node_check.differences(json.loads(current_node_file.read_text()), expected_node)
    else:
        result['node_version_differences'] = {'node_receipt': 'missing'}
    if (state != 'Terminated' or info.get('exit_code') != 0 or verification.get('status') != 'verified'
            or result['node_version_differences']):
        result['outcome'] = 'failed_preserved'
    else:
        result['outcome'] = 'verified'
    return result


def frozen_analysis():
    """Merge and plot strictly with the source snapshot used by shard zero."""
    source_folder = MONITOR / 'frozen-source'
    if source_folder.exists():
        raise FileExistsError('Frozen analysis directory already exists; inspect before retry')
    source_folder.mkdir()
    snapshot = ROOT / 'outputs/prospective_grid5000' / RUNS[0] / 'snapshot.tar.gz'
    with tarfile.open(snapshot, 'r:gz') as tar:
        tar.extractall(source_folder, filter='data')
    config = source_folder / 'inputs/final_config.json'
    cfg = json.loads(config.read_text())
    for path, expected in cfg['final_source_sha256'].items():
        if hashlib.sha256((source_folder / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Frozen analysis source differs from final protocol: {path}')
    env = os.environ.copy()
    env.update(PYTHONPATH=str(source_folder / 'src'), PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg')
    merged = MONITOR / 'merged'
    shards = [str(ROOT / 'outputs/prospective_grid5000' / run / 'remote/output') for run in RUNS]
    subprocess.run([sys.executable, str(source_folder / 'scripts/merge_prospective_campaign.py'),
                    '--config', str(config), '--shards', *shards, '--output', str(merged)],
                   cwd=source_folder, env=env, check=True)
    # The plotting module is part of the frozen scientific sources. A tiny
    # caller records the exact input digest; it never edits the manuscript.
    caller = ('import hashlib,json,sys;from pathlib import Path;'
              'from cora.reconfiguration.prospective_figures import render_figures;'
              'p=Path(sys.argv[1]);b=p.read_bytes();'
              'render_figures(json.loads(b),sys.argv[2],stage="final",'
              'input_sha256=hashlib.sha256(b).hexdigest(),include_secondary=True)')
    for report_name, figure_name in (('report.json', 'figures-primary'),
                                     ('calibrated_report.json', 'figures-calibrated'),
                                     ('controlled_report.json', 'figures-controlled')):
        subprocess.run([sys.executable, '-c', caller, str(merged / report_name), str(MONITOR / figure_name)],
                       cwd=source_folder, env=env, check=True)
    renderer = MONITOR / 'candidate-renderer.py'
    renderer_hash = (MONITOR / 'candidate-renderer.sha256').read_text().strip()
    if hashlib.sha256(renderer.read_bytes()).hexdigest() != renderer_hash:
        raise ValueError('The sealed candidate renderer changed')
    candidate = MONITOR / 'candidate'
    subprocess.run([sys.executable, str(renderer), '--merged', str(merged), '--output', str(candidate)],
                   cwd=source_folder, env=env, check=True)
    return {'merged': str(merged), 'figures': [str(MONITOR / x) for x in
            ('figures-primary', 'figures-calibrated', 'figures-controlled')],
            'candidate': str(candidate), 'candidate_renderer_sha256': renderer_hash}


def monitor(interval=60):
    MONITOR.mkdir(parents=True, exist_ok=True)
    with (MONITOR / 'monitor.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('A monitor is already running')
        expected_node = json.loads(PILOT_NODE.read_text())
        statuses = {}
        log('monitor_started', pid=os.getpid(), run_ids=RUNS,
            persistence='local process; workstation and network must remain available')
        while True:
            for run_id in RUNS:
                if statuses.get(run_id, {}).get('outcome') in ('verified', 'failed_preserved'):
                    continue
                try:
                    previous = statuses.get(run_id, {})
                    current = poll_one(run_id, expected_node)
                    statuses[run_id] = current
                    if (current.get('state'), current.get('outcome')) != (previous.get('state'), previous.get('outcome')):
                        log('job_state', run_id=run_id, **current)
                except subprocess.CalledProcessError as exc:
                    # SSH/rsync errors are transient; they never trigger an OAR submission.
                    log('transport_error', run_id=run_id, error=repr(exc))
                except Exception as exc:
                    # Integrity/format errors are preserved and never silently retried.
                    statuses[run_id] = {'outcome': 'failed_preserved', 'error': repr(exc)}
                    log('job_error', run_id=run_id, error=repr(exc))
                save_status({'status': 'monitoring', 'shards': statuses})
            if len(statuses) == len(RUNS) and all(x.get('outcome') in ('verified', 'failed_preserved') for x in statuses.values()):
                if any(x.get('outcome') != 'verified' for x in statuses.values()):
                    save_status({'status': 'failed_preserved', 'shards': statuses})
                    log('monitor_finished_with_failures')
                    return 1
                try:
                    log('merge_started')
                    outputs = frozen_analysis()
                    save_status({'status': 'complete', 'shards': statuses, **outputs})
                    log('monitor_complete', **outputs)
                    return 0
                except Exception as exc:
                    save_status({'status': 'analysis_error_preserved', 'shards': statuses, 'error': repr(exc)})
                    log('analysis_error', error=repr(exc))
                    return 1
            time.sleep(interval)


if __name__ == '__main__':
    raise SystemExit(monitor())

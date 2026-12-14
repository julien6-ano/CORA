#!/usr/bin/env python3
"""Reconcile auxiliary walltime reservations after the original jobs finish.

This monitor neither changes the cohort state file nor submits OAR requests.
The authoritative allocation ledger and its locking remain on Rennes.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from prospective_grid5000 import LEDGER, RENNES, ledger, shellquote, ssh

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / 'outputs/brasier-external-cohort-grid5000-20261205/walltime-reconciliation.jsonl'
JOBS = {
    7122282: 'cora-external-bras-a003147cb1b9',
    7122283: 'cora-external-bras-b50689756e69',
    7122284: 'cora-external-bras-d92eaa20480e',
    7122285: 'cora-external-bras-126aaa19ce50',
}


def log(event, **details):
    record = {'utc': datetime.now(timezone.utc).isoformat(), 'event': event, **details}
    with LOG.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps(record, sort_keys=True), flush=True)


def main():
    pending = set(JOBS)
    log('monitor_started', jobs=sorted(pending))
    while pending:
        try:
            data = json.loads(ssh(RENNES, 'cat ' + shellquote(LEDGER)).stdout)
            entries = data['allocations']
            for job in sorted(pending.copy()):
                original = entries.get(JOBS[job])
                auxiliary_id = f'cora-external-walltime-{job}'
                auxiliary = entries.get(auxiliary_id)
                if auxiliary is None:
                    continue
                if auxiliary.get('stage') != 'final' or auxiliary.get('cores') != 8 or auxiliary.get('reserved_core_hours') != 8:
                    raise ValueError(f'Unexpected auxiliary reservation: {auxiliary_id}')
                if auxiliary.get('state') == 'completed':
                    if auxiliary.get('actual_core_hours') != 0:
                        raise ValueError(f'Auxiliary unexpectedly charged: {auxiliary_id}')
                    log('already_reconciled', job=job, auxiliary=auxiliary_id)
                    pending.remove(job)
                elif original and original.get('state') == 'completed' and 'actual_core_hours' in original:
                    log('settlement_attempt', job=job, auxiliary=auxiliary_id,
                        original_actual_core_hours=original['actual_core_hours'])
                    result = ledger('finish', auxiliary_id, elapsed=0, stage='final')
                    log('settlement_complete', job=job, auxiliary=auxiliary_id, result=result)
                    pending.remove(job)
        except Exception as exc:
            log('monitor_error', error=repr(exc), pending=sorted(pending))
        if pending:
            time.sleep(30)
    log('monitor_complete')


if __name__ == '__main__':
    main()

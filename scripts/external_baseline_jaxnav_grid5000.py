#!/usr/bin/env python3
"""Isolated transport for a *new* sealed JaxNav baseline cohort.

Reuse the audited Grid'5000 transport and ledger without changing the prior
campaign paths.  The caller must supply a sealed protocol and unique seed list
before preparation.  Submission is one-shot; polling never resubmits failures.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ['CORA_JAX_DEEP_PHASE'] = 'final'
import jaxnav_deep_grid5000 as transport

ROOT = Path(__file__).resolve().parents[1]
RUN = 'external-baseline-jaxnav-v2-20261205'
transport.LOCAL = ROOT / 'outputs' / RUN
transport.REMOTE = '/home/jsoule/cora-' + RUN
transport.STATE = transport.LOCAL / 'state.json'
# Preserve the previous eight-shard launch shape and conservative accounting.
# The one-hour allocation upper bound is distinct from measured use.


def verify_comparison_seal(seal_path):
    root = ROOT.resolve()
    seal = json.loads(Path(seal_path).read_text())
    if seal.get('format') != 'cora-external-baseline-jaxnav-v1':
        raise ValueError('Wrong comparison seal format')
    expected = dict(seal['comparison_sources_sha256'])
    expected[seal['comparison_snapshot']] = seal['comparison_snapshot_sha256']
    expected[seal['comparison_spec']] = seal['comparison_spec_sha256']
    for name, value in expected.items():
        target = (root/name).resolve(strict=True)
        if not target.is_relative_to(root) or not target.is_file():
            raise ValueError('Unsafe or missing comparison artifact: ' + name)
        if hashlib.sha256(target.read_bytes()).hexdigest() != value:
            raise ValueError('Frozen comparison artifact changed: ' + name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('prepare', 'submit', 'poll'))
    p.add_argument('--seal', type=Path)
    args = p.parse_args()
    if args.action == 'prepare':
        if args.seal is None:
            p.error('prepare requires an independently frozen --seal')
        verify_comparison_seal(args.seal)
        transport.prepare(args.seal)
    elif args.action == 'submit':
        state = json.loads(transport.STATE.read_text())
        verify_comparison_seal(ROOT / state['seal'])
        transport.submit()
    else:
        transport.poll()


if __name__ == '__main__':
    main()

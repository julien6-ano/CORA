"""Capture the OAR runtime and fail if its package versions differ from the pilot."""
import datetime
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import sys

PACKAGES = ('jax', 'jaxlib', 'flax', 'numpy', 'scipy', 'jaxmarl')


def differences(actual, expected):
    return {key: {'pilot': expected.get(key), 'current': actual.get(key)}
            for key in ('python', 'versions') if expected.get(key) != actual.get(key)}


def capture(path, pilot_node):
    data = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'hostname': platform.node(), 'affinity': sorted(os.sched_getaffinity(0)),
            'python': sys.version, 'executable': sys.executable,
            'versions': {p: md.version(p) for p in PACKAGES},
            'oar': {k: v for k, v in os.environ.items() if k.startswith('OAR_')},
            'version_comparison_limitation': 'Distribution version equality does not prove binary identity.'}
    Path(path).write_text(json.dumps(data, indent=2) + '\n')
    if pilot_node != 'none':
        delta = differences(data, json.loads(Path(pilot_node).read_text()))
        if delta:
            raise SystemExit('Python/dependency versions differ from the pilot: ' + json.dumps(delta, sort_keys=True))


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('usage: check_prospective_node.py OUTPUT_JSON PILOT_NODE_OR_NONE')
    capture(sys.argv[1], sys.argv[2])

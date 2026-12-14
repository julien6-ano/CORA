#!/usr/bin/env python3
"""Verify the supplied, derived numeric records; does not replay the simulator."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import sys
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value: bool, message: str) -> None:
    if not value:
        raise ValueError(message)


def verify(root: Path) -> dict:
    root = root.resolve()
    entries = {}
    for line in (root / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        path = (root / name).resolve()
        require(path.is_relative_to(root) and path.is_file() and name not in entries, 'invalid manifest entry')
        require(sha(path) == digest, f'digest mismatch: {name}')
        entries[name] = digest
    found = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p.name != 'SHA256SUMS'}
    require(found == set(entries), 'unexpected or missing files')

    source = root / 'scripts/review_jaxnav_evidence.py'
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('review_jaxnav_evidence', source)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.ROOT = root
    for path in (f'{module.DEEP}/report.json', module.DEEP_SEAL):
        require(sha(root / path) == module.PINNED[path], f'original fingerprint mismatch: {path}')
    module.PROTOCOL = 'configs/decision-plans.json'
    report, seal, protocol = module.load(f'{module.DEEP}/report.json'), module.load(module.DEEP_SEAL), module.load(module.PROTOCOL)
    require(report['seal_sha256'] == module.PINNED[module.DEEP_SEAL], 'report seal differs')
    projection = json.loads((root / 'projected-units.json').read_text())
    require(projection['kind'] == 'derived-numeric-projection', 'unexpected projection')
    units = {int(k): v for k, v in projection['units'].items()}
    require(len(units) == 200 and set(units) == set(seal['assessment_seeds']), 'unit set differs')
    summaries = module.check_deep(report, units, seal)

    certified = {}
    for context in ('isolated', 'shared'):
        for access in ('full', 'restricted'):
            plan = protocol['plans'][f'jaxnav/{context}/{access}']
            features = np.asarray(plan['features'], dtype=float)
            base = int(plan['baseline'])
            states = [tuple(s) for s in plan['states']]
            lookup = {state: i for i, state in enumerate(states)}
            rectangles = []
            for a, b in itertools.combinations(sorted({s[0] for s in states}), 2):
                for c, d in itertools.combinations(sorted({s[1] for s in states}), 2):
                    corners = ((a, c), (a, d), (b, c), (b, d))
                    if all(z in lookup for z in corners):
                        rectangles.append([lookup[z] for z in corners])
            require(rectangles == report['interaction_rectangles'][context], 'interaction rectangles differ')
            for design in ('rank_repeat', 'breadth', 'decision'):
                key = f'{context}/{access}/{design}'
                probes = np.flatnonzero(np.asarray(plan['plan'][design]) > 0)
                matrix = features[probes]
                rank = np.linalg.matrix_rank(matrix)
                identifiable = sum(np.linalg.matrix_rank(np.vstack([matrix, features[t]-features[base]])) == rank
                                   for t in range(len(features)))
                require(identifiable == report['structural_metrics'][key]['identifiable'], 'identifiability differs')
                count = 0
                for row in report['records'][key]:
                    view = units[row['seed']][context]['views'][access][design]
                    ref = row['reference']
                    contrasts = [ref[i] - ref[j] - ref[k] + ref[l] for i, j, k, l in rectangles]
                    require(np.allclose(contrasts, row['interaction_contrasts'], atol=1e-10, rtol=0),
                            'interaction contrasts differ')
                    selected, ints = row['selected']['conditioned'], row['intervals']
                    require(ints == view['selection']['intervals'], 'intervals differ from projected unit')
                    tested = view['experiments']
                    selected_interval = ints.get(str(selected))
                    upper = [ints[str(i)][1] for i in tested if str(i) in ints]
                    positive = selected_interval is not None and selected_interval[0] > 1e-8
                    above = positive and len(upper) == len(tested) and selected_interval[0] > max(upper) + 1e-8
                    require(bool(above) == bool(row['lcb_better_tested_upper']), 'tested-upper flag differs')
                    count += bool(above and row['untested'])
                certified[key] = {'identifiable': int(identifiable), 'untested_above_tested': count}
    return {'status': 'passed', 'unit_count': len(units), 'groups': summaries,
            'structural_and_interval_checks': certified,
            'scope': 'derived records; no replay, original unit hashes, calibration or provenance verified'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.folder), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()

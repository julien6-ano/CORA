"""Audit exploratory JaxNav interaction cases without changing archived data.

The sensitivity grid was defined after the original results. H3 is checked
after selection on the *same* recorded deterministic catalogue. This is not
a prospective guarantee, an independent reference, or a new simulation.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts.audit_jaxnav_conditional_graph import exact_intervals, nominal_costs


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / 'outputs/prospective_grid5000/final-20261205-sensitivity-jaxnav'
MONITOR = ROOT / 'outputs/prospective_grid5000/final-20261205-monitor'
SNAPSHOT = MONITOR / 'frozen-source'
SELECT_KEYS = ('features', 'experiments', 'means', 'radii', 'costs',
               'structural_bound', 'baseline', 'targets')
REPLAY = '''import json,sys
from cora.reconfiguration.prospective import select
keys = %r
views = json.load(sys.stdin)
out = []
for view in views:
    result = select(*(view[k] for k in keys))
    out.append({'methods': result['methods'], 'intervals': result['affine']['intervals'],
                'adoption_authorized': result['adoption_authorized']})
json.dump(out, sys.stdout, allow_nan=False)
''' % (SELECT_KEYS,)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def interaction(states, values):
    """Largest two-group rectangle contrast, as an exact decimal rational."""
    if len(states) != len(values) or len({tuple(s) for s in states}) != len(states):
        raise ValueError('invalid catalogue')
    catalog = {tuple(state): Fraction(str(value)) for state, value in zip(states, values)}
    left = sorted({s[0] for s in catalog})
    right = sorted({s[1] for s in catalog})
    contrasts = []
    for a, b in itertools.combinations(left, 2):
        for c, d in itertools.combinations(right, 2):
            corners = ((a, c), (a, d), (b, c), (b, d))
            if all(p in catalog for p in corners):
                signed = catalog[corners[0]] - catalog[corners[1]] - catalog[corners[2]] + catalog[corners[3]]
                contrasts.append((abs(signed), signed, corners))
    if not contrasts:
        raise ValueError('no complete factorial rectangle')
    magnitude, signed, corners = max(contrasts)
    return {'rectangles': len(contrasts), 'absolute_max': float(magnitude),
            'signed_exact': str(signed), 'corners': corners}


def audit_case(scene, row, replay):
    """Check a candidate after replay from the test-only view.

    The full catalogue is used only below, after the replayed choice and
    computed lower bounds have been fixed.
    """
    experiments, target = scene['experiments'], row['cora']['selected']
    if (scene['domain'] != 'jaxnav' or scene['context'] != 'shared'
            or scene['metadata']['access'] != 'full' or any(scene['radii'])
            or scene['scene_seed'] != row['scene_seed']
            or target in experiments or target not in scene['targets']
            or target not in scene['accessible']
            or replay['methods']['cora'] != target
            or replay['adoption_authorized'] is not False):
        raise ValueError('not an archived full-access, untested proposal')
    if row['eta_factor'] != .5 or row['eta'] != scene['structural_bound'] * .5:
        raise ValueError('sensitivity bound mismatch')
    eta = row['eta']
    states, features = scene['states'], scene['features']
    costs = nominal_costs(states, scene['baseline'])
    if any(abs(float(a) - b) > 1e-12 for a, b in zip(costs, scene['costs'])):
        raise ValueError('nominal shortest-path costs differ')
    targets = list(dict.fromkeys(experiments + [target]))
    bounds = exact_intervals(states, features, experiments, scene['means'], eta,
                             scene['baseline'], targets, costs)
    selected_lower = bounds[target][0]
    tested_upper = max(bounds[t][1] for t in experiments)
    margin = selected_lower - tested_upper
    aff = {entry['target']: entry for entry in replay['intervals']}
    for t, (low, high) in bounds.items():
        entry = aff[t]
        if (not entry['identifiable'] or abs(float(low)-entry['lower']) > 1e-8
                or abs(float(high)-entry['upper']) > 1e-8):
            raise ValueError('rational graph bound differs from frozen affine solver')
    if selected_lower <= 0 or margin <= 0:
        raise ValueError('selected bound is not strictly above zero and tested upper bounds')

    reference = scene['reference_means']
    if len(reference) != len(states) or any(scene['metadata']['reference_radii']):
        raise ValueError('not a complete recorded deterministic catalogue')
    if any(Fraction(str(y)) != Fraction(str(reference[e]))
           for e, y in zip(experiments, scene['means'])):
        raise ValueError('recorded reference and decision probes differ')
    # Feasibility of the full residual box is an exact rational negative-cycle
    # check, applied only after the target, eta and intervals are fixed.
    exact_intervals(states, features, list(range(len(states))), reference, eta,
                    scene['baseline'], [scene['baseline']], costs)
    diagnostic = interaction(states, reference)
    if diagnostic['absolute_max'] <= 1e-5:
        raise ValueError('no interaction above the numerical diagnostic threshold')
    truth = [Fraction(str(v)) for v in reference]
    observed_margin = (truth[target] - costs[target]
                       - max(truth[t] - costs[t] for t in experiments))
    if observed_margin <= 0:
        raise ValueError('reference does not beat the tested targets')
    return {'scene_seed': scene['scene_seed'], 'target': target, 'target_state': states[target],
            'eta': eta, 'selected_lower': float(selected_lower),
            'margin_over_tested_upper': float(margin), 'reference_margin_over_tested': float(observed_margin),
            'interaction': diagnostic, 'h3_full_catalogue_exact_decimal_feasible': True,
            'target_was_accessible': True, 'target_was_tested': False}


def run():
    audit_path = Path(__file__).resolve()
    graph_path = ROOT/'scripts/audit_jaxnav_conditional_graph.py'
    own_sha, graph_sha = sha(audit_path), sha(graph_path)
    protocol_path, results_path = ANALYSIS/'protocol.json', ANALYSIS/'results.json'
    completion = json.loads((ANALYSIS/'completed.json').read_text())
    if (completion['status'] != 'complete' or completion['protocol_sha256'] != sha(protocol_path)
            or completion['results_sha256'] != sha(results_path)):
        raise ValueError('sensitivity archive integrity failed')
    protocol, rows = json.loads(protocol_path.read_text()), json.loads(results_path.read_text())
    merged = MONITOR/'merged/manifest.json'
    if protocol['merged_manifest_sha256'] != sha(merged):
        raise ValueError('merged archive manifest differs')
    source_hashes = json.loads(merged.read_text())['source_sha256']
    for name, digest in source_hashes.items():
        p = SNAPSHOT/name
        if not p.is_file() or sha(p) != digest:
            raise ValueError(f'archived source mismatch: {name}')
    group = [r for r in rows if r['context'] == 'shared' and r['access'] == 'full' and r['eta_factor'] == .5]
    if len(group) != 86 or len({r['scene_seed'] for r in group}) != 86:
        raise ValueError('sensitivity group is incomplete')
    diag_path = ANALYSIS/'h3_diagnostic_summary.json'
    diagnostic = json.loads(diag_path.read_text())
    if diagnostic['protocol_sha256'] != sha(protocol_path):
        raise ValueError('H3 diagnostic refers to another sensitivity protocol')
    cells = [r for r in diagnostic['groups'] if r['context'] == 'shared'
             and r['access'] == 'full' and r['eta_factor'] == .5]
    if len(cells) != 1 or sum(cells[0]['counts'].values()) != len(group):
        raise ValueError('H3 diagnostic is incomplete')
    selected = [r for r in group if r['cora']['selected_untested']]
    scene_hashes, scenes, public = {}, [], []
    for row in selected:
        paths = list(ROOT.glob('outputs/prospective_grid5000/cora-prospective-final-20261205-s*/'
                               f'remote/output/jaxnav/shared/{row["scene_seed"]}/full/scene.json'))
        if len(paths) != 1:
            raise ValueError('missing or duplicate archived scene')
        p = paths[0]; relative = str(p.relative_to(ROOT)); digest = sha(p)
        if protocol['scene_hashes_sha256'].get(relative) != digest:
            raise ValueError('scene checksum differs from sensitivity protocol')
        scene = json.loads(p.read_text()); view = {k: scene[k] for k in SELECT_KEYS}
        view['structural_bound'] *= .5
        scene_hashes[str(row['scene_seed'])] = digest
        scenes.append(scene); public.append(view)
    env = os.environ.copy()
    env.update(PYTHONPATH=str(SNAPSHOT/'src'), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1')
    process = subprocess.run([sys.executable, '-c', REPLAY], input=json.dumps(public), text=True,
                             capture_output=True, check=True, cwd=ROOT, env=env)
    replay = json.loads(process.stdout)
    if len(replay) != len(selected):
        raise ValueError('frozen selector replay returned the wrong number of cases')
    cases = [audit_case(s, r, a) for s, r, a in zip(scenes, selected, replay)]
    for name, digest in source_hashes.items():
        if sha(SNAPSHOT/name) != digest:
            raise ValueError('archived source changed during replay')
    if sha(audit_path) != own_sha or sha(graph_path) != graph_sha:
        raise ValueError('audit source changed during execution')
    return {'status': 'complete', 'selection_group_size': len(group), 'untested_proposals': len(cases),
            'audit_script_sha256': own_sha, 'graph_checker_sha256': graph_sha,
            'merged_manifest_sha256': sha(merged), 'python_version': sys.version.split()[0],
            'protocol_sha256': sha(protocol_path), 'results_sha256': sha(results_path),
            'h3_diagnostic_sha256': sha(diag_path), 'group_h3_diagnostic': cells[0]['counts'],
            'group_simultaneous_coverage': sum(r['point_coverage'] for r in group),
            'scene_sha256': scene_hashes, 'cases': cases,
            'scope': ('Exploratory eta grid chosen after original outcomes; all targets accessible but untested. '
                      'The recorded deterministic catalogue is reused for diagnostic, not independent episodes. '
                      'Exact checks concern archived decimal values, not physical transitions, provenance, '
                      'future scenes, or numerical simulator validity. No prospective H3 guarantee is established.')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    path = args.output.resolve()
    if not path.is_relative_to(ROOT/'experiments') or path.exists():
        raise ValueError('output must be a new path in experiments/')
    report = run()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps({'scenes': report['selection_group_size'],
                      'untested_proposals': report['untested_proposals']}, indent=2))


if __name__ == '__main__':
    main()

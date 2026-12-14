"""Build a local replay capsule for the post-hoc shared-passage group.

No publishing or modification of archived outputs. The capsule carries the
recorded 86 views and references, not the physical simulator or independent
provenance. Values can be identifying; human review remains necessary.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT/'outputs/prospective_grid5000/final-20261205-sensitivity-jaxnav'
MONITOR = ROOT/'outputs/prospective_grid5000/final-20261205-monitor'
REPORT = ROOT/'experiments/prospective_native_interaction_posthoc_20261212_v3/report.json'
REPORT_SHA256 = '61744d31d795f1506c3c274cc81023d1d115c7b746059c9e6070617982349c1f'
SOURCE_PATHS = ('src/cora/reconfiguration/prospective.py',
                'src/cora/reconfiguration/box_reconstruction.py',
                'src/cora/reconfiguration/identified_set.py')
PUBLIC_KEYS = ('states', 'features', 'experiments', 'means', 'radii', 'costs',
               'baseline', 'targets', 'accessible', 'structural_bound')
README = '''# Local draft: post-hoc JaxNav interaction checks

This capsule contains all 86 recorded shared-passage, full-access views from an
exploratory sensitivity replay, including the 80 cases with no untested choice,
the 12 full-catalogue H3 violations and all finite-interval coverage failures.
The targets were accessible for testing, but the selected six were not tested.
It carries compact decision views and the recorded deterministic catalogues.
It does NOT contain the physical simulator or independent reference episodes.

The sensitivity grid was fixed only after the original results were inspected.
The reduced model-error bound has no demonstrated prospective H3 guarantee.
The data and deterministic test values share the recorded scene. Exact rational
checks apply to the supplied decimal values, not the physical simulation. H3
and coverage diagnostics do not establish deployment safety or population
coverage. Archived paths, scene identifiers and timestamps were omitted, but
the values and code can be linked to other records. A complete anonymity and
licensing review is still required. SHA-256 checks ensure byte consistency,
not provenance or preregistration. The three selector files are copied from a
local frozen snapshot; their hashes alone do not prove when it was produced.

Run from the extracted directory, using a compatible Python environment with
NumPy and SciPy installed:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python verify.py

The verifier checks package hashes, runs the frozen selector on all public views
before loading the reference file, and then checks each selection, exact model
feasibility on the supplied catalogues, the 29 interaction rectangles, the six
candidate lower bounds and margins, and floating-point coverage at 1e-8.
The checked local environment used Python 3.12.3, NumPy 2.2.6 and SciPy 1.18.1;
its exact binary builds were not archived or tested in a clean environment.
'''


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return sha_bytes(path.read_bytes())


def json_bytes(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()


def collect():
    if sha(REPORT) != REPORT_SHA256:
        raise ValueError('audited report fingerprint differs')
    report = json.loads(REPORT.read_text())
    protocol_file, results_file = ANALYSIS/'protocol.json', ANALYSIS/'results.json'
    completed = json.loads((ANALYSIS/'completed.json').read_text())
    if (completed['status'] != 'complete' or completed['protocol_sha256'] != sha(protocol_file)
            or completed['results_sha256'] != sha(results_file)
            or report['protocol_sha256'] != sha(protocol_file)
            or report['results_sha256'] != sha(results_file)):
        raise ValueError('sensitivity archive fingerprints differ')
    protocol = json.loads(protocol_file.read_text())
    manifest_path = MONITOR/'merged/manifest.json'
    if sha(manifest_path) != protocol['merged_manifest_sha256'] or sha(manifest_path) != report['merged_manifest_sha256']:
        raise ValueError('merged manifest fingerprint differs')
    manifest = json.loads(manifest_path.read_text())
    source = MONITOR/'frozen-source'
    source_bytes = {}
    for name in SOURCE_PATHS:
        payload = (source/name).read_bytes()
        if sha_bytes(payload) != manifest['source_sha256'][name]:
            raise ValueError('selector snapshot differs')
        source_bytes['frozen_selector/'+Path(name).name] = payload
    rows = json.loads(results_file.read_text())
    group = [r for r in rows if r['context'] == 'shared' and r['access'] == 'full' and r['eta_factor'] == .5]
    if len(group) != 86 or len({r['scene_seed'] for r in group}) != 86:
        raise ValueError('sensitivity group incomplete')
    cases = {r['scene_seed']: r for r in report['cases']}
    if len(cases) != report['untested_proposals'] or set(cases) != {
            r['scene_seed'] for r in group if r['cora']['selected_untested']}:
        raise ValueError('positive cases differ from audit')
    public, reference = [], []
    for row in group:
        matches = list(ROOT.glob('outputs/prospective_grid5000/cora-prospective-final-20261205-s*/'
                                 f'remote/output/jaxnav/shared/{row["scene_seed"]}/full/scene.json'))
        if len(matches) != 1:
            raise ValueError('missing or duplicate scene')
        path = matches[0]; relative = str(path.relative_to(ROOT))
        if protocol['scene_hashes_sha256'].get(relative) != sha(path):
            raise ValueError('scene checksum differs from sensitivity protocol')
        scene = json.loads(path.read_text())
        if (scene['scene_seed'] != row['scene_seed'] or scene['metadata']['access'] != 'full'
                or scene['domain'] != 'jaxnav' or scene['context'] != 'shared'
                or any(scene['radii']) or any(scene['metadata']['reference_radii'])
                or len(scene['reference_means']) != 20):
            raise ValueError('not the expected deterministic scene')
        public_view = {k: scene[k] for k in PUBLIC_KEYS}
        public_view['structural_bound'] *= .5
        if public_view['structural_bound'] != row['eta']:
            raise ValueError('sensitivity eta differs')
        stored_result = json.loads(path.with_name('result.json').read_text())
        d = stored_result['evaluation']['H3_diagnostic']
        residual = d['reference_minimax_residual']
        if residual is None or d['maximum_reference_radius'] != 0:
            raise ValueError('missing deterministic H3 diagnostic')
        bound = row['eta']; tolerance = 1e-8*(1+residual+bound)
        expected = {'selected': row['cora']['selected'], 'untested': row['cora']['selected_untested'],
                    'coverage': row['point_coverage'], 'h3_compatible': residual <= bound+tolerance}
        if row['scene_seed'] in cases:
            case = cases[row['scene_seed']]
            expected.update({key: case[key] for key in ('selected_lower','margin_over_tested_upper',
                                                        'reference_margin_over_tested')})
            expected['interaction_max'] = case['interaction']['absolute_max']
        public.append(public_view)
        reference.append({'values': scene['reference_means'], 'expected': expected})
    if (sum(r['expected']['untested'] for r in reference),
            sum(r['expected']['h3_compatible'] for r in reference),
            sum(r['expected']['coverage'] for r in reference)) != (6,74,81):
        raise ValueError('group summaries differ')
    files = {'README.txt': README.encode(), 'public_views.json': json_bytes(public),
             'reference_views.json': json_bytes(reference),
             'verify.py': (ROOT/'scripts/verify_native_interaction_capsule.py').read_bytes(),
             'frozen_selector/__init__.py': b'', **source_bytes}
    files['SHA256SUMS'] = ''.join(f'{sha_bytes(data)}  {name}\n' for name,data in sorted(files.items())).encode()
    return files


def build(output):
    path = output.resolve()
    if not path.is_relative_to(ROOT/'experiments') or path.exists():
        raise ValueError('output must be a new path in experiments/')
    files = collect()
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, 'x') as archive:
        for name,data in sorted(files.items()):
            info = ZipInfo(name, date_time=(1980,1,1,0,0,0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compresslevel=9)
    return {'size': path.stat().st_size, 'sha256': sha(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.output), indent=2))


if __name__ == '__main__':
    main()

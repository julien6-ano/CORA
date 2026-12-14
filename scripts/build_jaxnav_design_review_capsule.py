#!/usr/bin/env python3
"""Build a derived numeric review capsule from locally manifested JaxNav units."""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

from scripts import review_jaxnav_evidence as review

ROOT = Path(__file__).resolve().parents[1]
README = """JaxNav design study: derived numeric review capsule

Run with Python 3 and NumPy installed:
    python verify.py .

The capsule contains the frozen report, its original seal, derived numerical
plans, a projection of 200 local unit files, and the accounting code.
It checks both contexts and both access conditions, with three designs each.
It independently computes shortest swap costs, regrets, paired bootstrap
intervals, finite-interval coverage against the supplied reference values,
feature-rank identifiability, factorial contrasts and the recorded comparison
of untested lower bounds with tested upper bounds. It checks H3 labels
against the stored bounds.

The producer checked every complete unit's seal and result hash against its
local status and manifest before deriving the projection. The original unit
files, statuses and manifests are not included; their hashes cannot be
reverified here. The numerical plans are also a derived projection of the
original protocol. The projected results, seeds, report and seal are mutually
dependent local records, not independent signatures or timestamps. The
capsule does not replay simulations or solvers, verify the original seeds or
data provenance, establish the H3 calibration, recompute H3 residuals, or
prove that assumptions hold in new scenes. The
bootstrap is approximate and conditional on the supplied calibration.
The script requires NumPy; its bootstrap relies on NumPy's random and
quantile implementation. This capsule was checked with NumPy 2.2.6. A
different NumPy release may fail the exact interval comparison.

Seeds and source fingerprints may enable linkage to external material.
A scan for selected known personal strings passed; this does not certify
anonymity, rights to redistribute dependencies, or independent provenance.
This capsule has not been published or submitted.
"""


def project(units: dict) -> dict:
    result = {}
    for seed, unit in sorted(units.items()):
        contexts = {}
        for context in ('isolated', 'shared'):
            data = unit[context]
            views = {}
            for access in ('full', 'restricted'):
                views[access] = {}
                for design in ('rank_repeat', 'breadth', 'decision'):
                    v = data['views'][access][design]
                    views[access][design] = {
                        'experiments': v['experiments'],
                        'scores': {name: {'selected': score['selected']} for name, score in v['scores'].items()},
                        'selection': {
                            'conditioned': v['selection']['conditioned'],
                            'intervals': {str(row['target']): [row['lower'], row['upper']]
                                          for row in v['selection']['intervals']
                                          if row.get('lower') is not None and row.get('upper') is not None},
                        },
                    }
            contexts[context] = {'reference': data['reference'], 'views': views}
        result[str(seed)] = contexts
    return {'kind': 'derived-numeric-projection', 'units': result}


def build(output: Path) -> None:
    output = output.resolve()
    if output.exists():
        raise ValueError('Refusing to overwrite an existing output')
    if not output.parent.is_dir():
        raise ValueError('Output directory must already exist')
    review.ROOT = ROOT
    for path in (f'{review.DEEP}/report.json', review.DEEP_SEAL, review.PROTOCOL):
        review.require(review.digest(ROOT / path) == review.PINNED[path], f'changed source: {path}')
    seal = review.load(review.DEEP_SEAL)
    report = review.load(f'{review.DEEP}/report.json')
    review.require(report['seal_sha256'] == review.PINNED[review.DEEP_SEAL], 'report seal differs')
    units = review.unit_index(review.DEEP, review.DEEP_SEAL)
    review.check_deep(report, units, seal)
    original_protocol = review.load(review.PROTOCOL)
    plans = {}
    for context in ('isolated', 'shared'):
        for access in ('full', 'restricted'):
            name = f'jaxnav/{context}/{access}'
            source = original_protocol['plans'][name]
            plans[name] = {key: source[key] for key in ('states', 'features', 'baseline', 'plan')}

    with tempfile.TemporaryDirectory(prefix='cora-design-review-') as tmp:
        folder = Path(tmp)
        files = {
            'README.txt': README.encode(),
            'projected-units.json': json.dumps(project(units), separators=(',', ':'), sort_keys=True).encode(),
            'configs/decision-plans.json': json.dumps({'plans': plans}, separators=(',', ':'), sort_keys=True).encode(),
            'scripts/review_jaxnav_evidence.py': (ROOT / 'scripts/review_jaxnav_evidence.py').read_bytes(),
            'verify.py': (ROOT / 'scripts/verify_jaxnav_design_review_capsule.py').read_bytes(),
        }
        for path in (f'{review.DEEP}/report.json', review.DEEP_SEAL):
            files[path] = (ROOT / path).read_bytes()
        forbidden = (b'/home/jsoule', b'jsoule@', b'paul.saves@', b'nicolas.verstaevel@')
        for name, data in files.items():
            if any(x.lower() in data.lower() for x in forbidden):
                raise ValueError(f'Known personal string found in {name}')
            dest = folder / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        manifest = ''.join(f'{hashlib.sha256(data).hexdigest()}  {name}\n' for name, data in sorted(files.items()))
        (folder / 'SHA256SUMS').write_text(manifest)
        from scripts.verify_jaxnav_design_review_capsule import verify
        verify(folder)
        with output.open('xb') as f, zipfile.ZipFile(f, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for p in sorted(folder.rglob('*')):
                if p.is_file():
                    info = zipfile.ZipInfo(str(p.relative_to(folder)), (2020, 1, 1, 0, 0, 0))
                    info.compress_type = zipfile.ZIP_DEFLATED
                    info.external_attr = 0o644 << 16
                    z.writestr(info, p.read_bytes(), compresslevel=9)
    print(json.dumps({'status': 'passed', 'unit_count': len(units), 'bytes': output.stat().st_size,
                      'sha256': review.digest(output), 'scope': 'derived, partial numeric evidence'}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    build(parser.parse_args().output)


if __name__ == '__main__':
    main()

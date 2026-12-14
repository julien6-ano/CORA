"""Retrospective width diagnostic on the frozen BRASIER precision pilot.

This compares two pre-specified mathematical procedures on development data.
It does not establish a deployed method, select a final horizon, validate the
support/independence assumptions or turn this retrospective comparison into a
confirmatory analysis. The oracle/reference bank is diagnostic only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import cora.reconfiguration.paired_concentration as previous_module
import cora.reconfiguration.predictable_paired_confidence as predictable_module
from audit_brasier_precision_prefix_pilot import audit
from run_brasier_precision_prefix_pilot import SEEDS, PREFIXES
from cora.reconfiguration.paired_concentration import paired_intervals
from cora.reconfiguration.predictable_paired_confidence import predictable_paired_intervals


def compare_bank(bank, baseline, delta):
    """Return width summaries for the same paired observations and risk."""
    old = paired_intervals(bank, baseline, delta=delta, method='bernstein')
    new = predictable_paired_intervals(bank, baseline, delta=delta)
    if not np.array_equal(old['indices'], new['indices']):
        raise ValueError('Bound methods do not evaluate the same contrasts')
    if np.any(new['empty']):
        return {'status': 'empty_intersection', 'contrast_count': len(old['indices']),
                'empty_count': int(np.sum(new['empty'])), 'previous_median_width': None,
                'predictable_median_width': None, 'predictable_narrower_count': None,
                'predictable_wider_count': None}
    old_width = old['upper'] - old['lower']
    new_width = new['upper'] - new['lower']
    return {'status': 'ok', 'contrast_count': len(old_width), 'empty_count': 0,
            'previous_median_width': float(np.median(old_width)),
            'predictable_median_width': float(np.median(new_width)),
            'predictable_narrower_count': int(np.sum(new_width < old_width)),
            'predictable_wider_count': int(np.sum(new_width > old_width))}


def compare(root):
    root = Path(root)
    checked = audit(root)
    expected = {(context, seed, n) for context, seeds in SEEDS.items() for seed in seeds for n in PREFIXES}
    actual = {(r['context'], r['seed'], r['prefix']) for r in checked['verified_prefixes']}
    if actual != expected or len(checked['verified_prefixes']) != len(expected):
        raise ValueError('The complete pre-existing development pilot is required')
    # One family covers every territory, prefix and bank (2), and each bound
    # function independently splits its assigned error across the contrasts.
    family_count = len(expected) * 2
    delta = .05 / family_count
    rows = []
    for context, seeds in SEEDS.items():
        for seed in seeds:
            folder = root / 'units' / str(seed)
            manifest = json.loads((folder / 'manifest.json').read_text())
            for n in PREFIXES:
                path = folder / f'prefix-{n}.npz'
                path_digest = hashlib.sha256(path.read_bytes()).hexdigest()
                with np.load(path, allow_pickle=False) as archive:
                    for part in ('observations', 'reference'):
                        ids = archive[part + '_indices']
                        base = np.flatnonzero(ids == manifest['baseline'])
                        if len(base) != 1:
                            raise ValueError('Invalid baseline')
                        summary = compare_bank(archive[part + '_normalized_return'], int(base[0]), delta)
                        rows.append({'context': context, 'scene_seed': seed, 'horizon': n,
                                     'bank': part, 'input_sha256': path_digest, **summary})
    return {'format': 'cora-paired-bound-retrospective-development-v1',
            'scope': ('Retrospective development comparison of interval widths, not a pre-registered '
                      'evaluation or authorization. The confidence procedure was chosen after seeing these data.'),
            'conditions': ('For a fresh predeclared analysis, bounded support and common conditional '
                           'mean over ordered episodes are assumptions; contrasts may share episode keys. '
                           'Both methods have numerical, not verified outward-rounded arithmetic.'),
            'horizons': list(PREFIXES), 'family_banks': family_count,
            'family_error': .05, 'error_per_bank_horizon': delta,
            'risk_scope': ('Union over the declared banks and horizons only. The choice between two '
                           'methods after observing data is not covered; selecting the tighter interval '
                           'would require a further valid allocation.'),
            'center_scope': ('The predictable method has a weighted center and intersected intervals; '
                             'its contrast bounds are not boxes for individual organization means.'),
            'source_sha256': {Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                              for path in (__file__, previous_module.__file__, predictable_module.__file__)},
            'rows': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[1]
    out = args.output.resolve()
    if any(out.is_relative_to(path) for path in (args.root.resolve(), (repository / 'outputs').resolve(),
                                                 (repository / 'imports').resolve())):
        raise ValueError('Output must be outside archived inputs')
    report = compare(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f"Compared {len(report['rows'])} bank-prefix combinations; development only.")


if __name__ == '__main__':
    main()

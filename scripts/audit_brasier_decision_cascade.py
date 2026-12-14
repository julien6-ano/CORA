#!/usr/bin/env python3
"""Recheck a constant-witness decision on archived BRASIER boxes.

No simulator, reference data or optimization is passed to the precheck.  This
is a post-hoc check of supplied records, not evidence that H1--H5 hold.
"""
from __future__ import annotations

import argparse
from decimal import Decimal
from fractions import Fraction
import glob
import hashlib
import json
from pathlib import Path

import numpy as np

from cora.reconfiguration.lower_decision_cascade import lower_decision_cascade
from scripts.analyze_brasier_common_boxes import audit_scene

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/prospective_final_v1.json'
HISTORICAL = ROOT / 'experiments/brasier_common_box_obstruction_20261212_v2/report.json'
HISTORICAL_SHA = '28e1d509a3150a187315228e960db6e30c8e5183eefc5a066cc54436be080f10'
CONFIG_SHA = '8ecb6b3610af806ce12ffdbcdce3c7c9aaa065cf0465df6fb68ed071833066ed'
PATTERN = 'outputs/prospective_grid5000/cora-prospective-final-*/remote/output/brasier/*/*/*/scene.json'
CONTROLLED_SOURCES = (
    'scripts/audit_brasier_decision_cascade.py',
    'scripts/analyze_brasier_common_boxes.py',
    'src/cora/reconfiguration/constant_witness_decision.py',
    'src/cora/reconfiguration/lower_decision_cascade.py',
    'src/cora/reconfiguration/identified_lower.py',
    'src/cora/reconfiguration/common_box_obstruction.py',
    'src/cora/reconfiguration/identified_set.py',
    'src/cora/reconfiguration/prospective_brasier.py',
    'src/cora/reconfiguration/physical.py',
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inspect_precheck(scene, historical_selection, precheck=lower_decision_cascade):
    """Use exactly the binary64 box arithmetic of the historical selector."""
    y = np.asarray(scene['means'], dtype=float)
    rho = np.asarray(scene['radii'], dtype=float)
    if (y.ndim != 1 or rho.shape != y.shape or not np.isfinite(y).all()
            or not np.isfinite(rho).all() or np.any(rho < 0)):
        raise ValueError('invalid observations')
    lower, upper = y-rho, y+rho
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError('nonfinite binary64 box endpoint')
    structural_bound = float(scene['structural_bound'])
    if not np.isfinite(structural_bound):
        raise ValueError('nonfinite structural bound')
    kwargs = dict(features=scene['features'], experiments=scene['experiments'],
                  observation_lower=lower, observation_upper=upper,
                  costs=scene['costs'], baseline=scene['baseline'],
                  targets=scene['targets'], structural_bound=structural_bound,
                  coordinate_boxes_only=True)
    # The historical compatible-set LP had no explicit return_bounds. The
    # additional support check is separate and uses the assumed normalisation.
    plain = precheck(**kwargs)
    supported = precheck(**kwargs, return_bounds=(0., 1.))
    baseline = scene['baseline']
    for label, out in (('historical model', plain), ('assumed support', supported)):
        if (out.get('status') != 'witness' or out.get('suggested_index') != baseline
                or out.get('decision_route') != 'constant_witness' or out.get('lower_bounds') is not None
                or out.get('adoption_authorized') is not False
                or out.get('conditional_certificate') is not False
                or out.get('intervals') is not None or out.get('regret_upper_bound') is not None):
            raise ValueError(f'{label}: expected non-authorizing constant witness')
        value = Fraction.from_float(float(out['witness_value']))
        if any(not Fraction.from_float(float(a)) <= value <= Fraction.from_float(float(b))
               for a, b in zip(lower, upper)):
            raise ValueError(f'{label}: witness outside binary64 observations')
        if label == 'assumed support' and not Fraction(0) <= value <= Fraction(1):
            raise ValueError('witness outside assumed support')
    if historical_selection['methods']['cora'] != baseline or historical_selection['adoption_authorized'] is not False:
        raise ValueError('historical decision differs or authorizes deployment')
    lo = max([Fraction(0)] + [Fraction.from_float(float(a)) for a in lower])
    hi = min([Fraction(1)] + [Fraction.from_float(float(b)) for b in upper])
    if lo > hi:
        raise ValueError('independent exact binary64 intersection is empty')
    return {'historical_model_witness': True, 'assumed_support_witness': True,
            'historical_abstention_matches': True, 'width_binary64_exact': str(hi-lo),
            'probe_count': len(y), 'suggested_index': int(baseline)}


def run(output):
    destination = Path(output).resolve()
    if not destination.is_relative_to(ROOT/'experiments') or destination.exists():
        raise ValueError('output must be a new path below experiments/')
    if sha(HISTORICAL) != HISTORICAL_SHA or sha(CONFIG) != CONFIG_SHA:
        raise ValueError('historical audit or configuration fingerprint changed')
    old = json.loads(HISTORICAL.read_text())
    cfg = json.loads(CONFIG.read_text())
    if old.get('status') != 'complete':
        raise ValueError('historical audit incomplete')
    expected = {(c, int(seed), access) for c in cfg['brasier']['contexts']
                for seed in cfg['scene_seeds'] for access in cfg['access']}
    if len(expected) != 344:
        raise ValueError('unexpected set of historical views')
    recorded = {(r['context'], r['scene_seed'], r['access']): r for r in old['records']}
    if len(recorded) != len(old['records']) or set(recorded) != expected:
        raise ValueError('historical audit identities differ')
    paths = {}
    for path in map(Path, glob.glob(str(ROOT/PATTERN))):
        item = json.loads(path.read_text())
        key = item['context'], item['scene_seed'], item['metadata']['access']
        if key in paths:
            raise ValueError('duplicate archived view')
        paths[key] = path
    if set(paths) != expected:
        raise ValueError('archived view set differs')
    before = {name: sha(ROOT/name) for name in CONTROLLED_SOURCES}
    failures, rows = [], []
    for context, seed, access in sorted(expected):
        path = paths[context, seed, access]
        bank_path, result_path = path.parent/'raw_banks.npz', path.parent/'result.json'
        try:
            previous = recorded[context, seed, access]
            if (sha(path) != previous['scene_sha256'] or sha(bank_path) != previous['bank_sha256']
                    or sha(result_path) != previous['historical_result_sha256']):
                raise ValueError('view differs from pinned historical audit')
            scene = json.loads(path.read_text(), parse_float=Decimal)
            result = json.loads(result_path.read_text())
            with np.load(bank_path, allow_pickle=False) as archive:
                # Never load the archived reference or calibration partitions.
                bank = {k: archive[k] for k in ('observations_indices', 'observations_return',
                                                'observations_normalized_return')}
            old_check = audit_scene(scene, bank, result, cfg)
            if not old_check['constant_witness_exists'] or not old_check['historical_cora_abstained']:
                raise ValueError('historical witness or abstention differs')
            new_check = inspect_precheck(scene, result['selection'])
            rows.append({'context': context, 'scene_seed': seed, 'access': access,
                         'scene_sha256': previous['scene_sha256'], **new_check})
        except Exception as exc:
            failures.append({'context': context, 'scene_seed': seed, 'access': access,
                             'exception': type(exc).__name__, 'message': str(exc)})
    if before != {name: sha(ROOT/name) for name in CONTROLLED_SOURCES}:
        failures.append({'exception': 'SourceChanged', 'message': 'controlled code changed during audit'})
    groups = {}
    for context in cfg['brasier']['contexts']:
        for access in cfg['access']:
            group = [r for r in rows if r['context'] == context and r['access'] == access]
            widths = [Fraction(r['width_binary64_exact']) for r in group]
            groups[context+'/'+access] = {
                'checked_views': len(group), 'matching_abstentions': sum(r['historical_abstention_matches'] for r in group),
                'support_witnesses': sum(r['assumed_support_witness'] for r in group),
                'min_support_intersection_width_exact': str(min(widths)) if widths else None,
            }
    result = {
        'status': 'failed' if failures else 'complete',
        'scope': 'post-hoc comparison of binary64 coordinate boxes; no new simulator or LP run',
        'sources_sha256': before, 'historical_audit_sha256': HISTORICAL_SHA, 'config_sha256': CONFIG_SHA,
        'unit': '86 scenes per context, reused across full and restricted access; 344 views are not independent',
        'limitations': ['Historical CORA used affine bounds and a floating compatible-set feasibility diagnostic; '
                        'only its recorded decision is compared, not individual bounds.',
                        'No lower/upper intervals, regret bounds or deployment certificates are computed.',
                        'Support [0,1], observation coverage, H3, and physical costs remain assumptions.',
                        'No reference or calibration bank is read; hashes do not attest origin or chronology.'],
        'summary': groups, 'records': rows, 'failures': failures,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    result = run(parser.parse_args().output)
    print(json.dumps({'status': result['status'], 'summary': result['summary'],
                      'failures': result['failures']}, indent=2))
    if result['failures']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

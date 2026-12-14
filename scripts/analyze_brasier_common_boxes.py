#!/usr/bin/env python3
"""Post-hoc constant-witness audit of the archived BRASIER decision boxes.

No simulator, reference mean, calibration observation or selector is used to
construct the witness. The archived result is inspected only to record the
historical decision. This is not a new experiment or a deployment certificate.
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

from cora.reconfiguration.common_box_obstruction import constant_model_obstruction
from cora.reconfiguration.physical import hoeffding_radius
from cora.reconfiguration.prospective_brasier import fixed_experiments


ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit_scene(scene, bank, result, cfg):
    """Reconstruct the archived fixed decision boxes from their raw observations."""
    dc = cfg['brasier']
    context, access = scene['context'], scene['metadata']['access']
    meta = scene['metadata']
    states, features = scene['states'], scene['features']
    n = len(states)
    if (scene['domain'] != 'brasier' or context not in dc['contexts']
            or access not in cfg['access'] or n != 36 or len(features) != n):
        raise ValueError('unexpected scene, context, access or catalog')
    hidden = {(1, 1), (2, 2)} if access == 'restricted' else set()
    expected_access = [i for i, state in enumerate(states) if tuple(state) not in hidden]
    if scene['accessible'] != expected_access:
        raise ValueError('access does not match the fixed protocol')
    e = scene['experiments']
    if e != fixed_experiments(features, scene['baseline'], expected_access, dc['experiment_count']):
        raise ValueError('probe design differs from the fixed protocol')
    if (Decimal(str(scene['structural_bound'])) != Decimal(str(dc['structural_bound']))
            or Decimal(str(meta['delta_observation'])) != Decimal(str(dc['delta'])) or meta['horizon'] != dc['horizon']
            or meta['prefix'] != len(e) or meta['budget'] != len(e)*dc['observation_repetitions']
            or meta['observation_counts'] != [dc['observation_repetitions']]*len(e)):
        raise ValueError('bounds or budget differ from the frozen protocol')
    if meta['value_transform'] != '(raw_return-low)/(high-low); no clipping; known affine transformation of objective and deployment costs':
        raise ValueError('unexpected normalization')
    low, high = map(float, meta['return_range'])
    if not np.isfinite([low, high]).all() or low >= high:
        raise ValueError('invalid normalization range')
    normalized = np.asarray(bank['observations_normalized_return'], dtype=float)
    raw = np.asarray(bank['observations_return'], dtype=float)
    if (not np.array_equal(bank['observations_indices'], e)
            or normalized.shape != (len(e), dc['observation_repetitions'])
            or raw.shape != normalized.shape or not np.isfinite(normalized).all()
            or np.any((normalized < -1e-7) | (normalized > 1+1e-7))
            or not np.allclose(normalized, (raw-low)/(high-low), rtol=0., atol=1e-12)
            or not np.allclose(normalized.mean(axis=1), np.asarray(scene['means'], float), rtol=0., atol=1e-12)):
        raise ValueError('observation bank does not reproduce the saved means')
    radius = hoeffding_radius(0., 1., dc['observation_repetitions'], dc['delta']/len(e))
    if not np.allclose(np.asarray(scene['radii'], float), [radius]*len(e), rtol=0., atol=1e-12):
        raise ValueError('observation radii do not match the declared risk')
    proof = constant_model_obstruction(features, e, scene['means'], scene['radii'], scene['costs'],
                                       scene['baseline'], scene['targets'], support=(0, 1))
    recorded = result['evaluation']
    if any(recorded.get(k) != v for k, v in {'domain': 'brasier', 'context': context,
           'scene_seed': scene['scene_seed'], 'access': access, 'prefix': len(e),
           'budget': len(e)*dc['observation_repetitions']}.items()):
        raise ValueError('historical result identity does not match the scene')
    historical = result['selection']
    if historical['methods']['cora'] != scene['baseline'] or historical['adoption_authorized'] is not False:
        raise ValueError('historical CORA decision is not an abstention')
    return {'context': context, 'access': access, 'scene_seed': scene['scene_seed'],
            'probe_count': len(e), 'observation_episodes': len(e)*dc['observation_repetitions'],
            'delta_observation': dc['delta'], 'radius': radius, 'model_status': historical['model_status'],
            'historical_cora_abstained': True, **proof}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    dest = args.output.resolve()
    if any(dest.is_relative_to(ROOT / p) for p in ('outputs', 'imports')):
        raise ValueError('refusing to alter archived evidence')
    if dest.exists():
        raise FileExistsError(dest)
    cfg_path = ROOT / 'configs/prospective_final_v1.json'
    cfg = json.loads(cfg_path.read_text())
    expected = {(c, int(seed), access) for c in cfg['brasier']['contexts']
                for seed in cfg['scene_seeds'] for access in cfg['access']}
    pattern = str(ROOT / 'outputs/prospective_grid5000/cora-prospective-final-*/remote/output/brasier/*/*/*/scene.json')
    files = {}
    for path in map(Path, glob.glob(pattern)):
        data = json.loads(path.read_text())
        key = data['context'], int(data['scene_seed']), data['metadata']['access']
        if key in files:
            raise ValueError('duplicate archived scene')
        files[key] = path
    if set(files) != expected or len(expected) != 344:
        raise ValueError('archived scene set does not match the fixed protocol')
    rows = []
    for (context, seed, access), path in sorted(files.items()):
        scene = json.loads(path.read_text(), parse_float=Decimal)
        bank_path, result_path = path.parent/'raw_banks.npz', path.parent/'result.json'
        if scene['metadata']['raw_banks_sha256'] != sha(bank_path):
            raise ValueError('archived observation bank hash mismatch')
        # Only the observations partition is loaded. The independent reference
        # bank is irrelevant to the constant-model witness.
        with np.load(bank_path, allow_pickle=False) as bank:
            obs = {k: bank[k] for k in ('observations_indices', 'observations_return',
                                       'observations_normalized_return')}
        result = json.loads(result_path.read_text())
        row = audit_scene(scene, obs, result, cfg)
        rows.append({**row, 'scene_sha256': sha(path), 'bank_sha256': sha(bank_path),
                     'historical_result_sha256': sha(result_path)})
    summaries = {}
    for context in cfg['brasier']['contexts']:
        for access in cfg['access']:
            group = [r for r in rows if r['context'] == context and r['access'] == access]
            widths = [Fraction(r['intersection_upper_exact']) - Fraction(r['intersection_lower_exact']) for r in group]
            summaries[context+'/'+access] = {'scenes': len(group),
                'constant_witnesses': sum(r['constant_witness_exists'] for r in group),
                'historical_abstentions': sum(r['historical_cora_abstained'] for r in group),
                'min_support_clipped_intersection_width_exact': str(min(widths)),
                'min_support_clipped_intersection_width': float(min(widths)),
                'model_status_counts': {s: sum(r['model_status'] == s for r in group)
                                        for s in sorted({r['model_status'] for r in group})}}
    sources = ['scripts/analyze_brasier_common_boxes.py', 'src/cora/reconfiguration/common_box_obstruction.py',
               'src/cora/reconfiguration/prospective_brasier.py', 'src/cora/reconfiguration/physical.py',
               'configs/prospective_final_v1.json']
    report = {'status': 'complete', 'analysis': 'post-hoc diagnostic; no simulation or deployment',
              'scope': ('Only coordinate-wise observation boxes and additive model with explicit intercept; '
                        'paired constraints, additional structural assumptions and other data are excluded. '
                        'Physical support and box coverage are not established; source hashes do not prove provenance.'),
              'unit': '86 scenes per context, shared across the two access conditions; four groups are not independent',
              'proof': ('A constant return c in the intersection of all probe boxes and [0,1] is representable by '
                        'the intercept, has zero residual for every eta >= 0, and gives net gain -cost <= 0 for each target.'),
              'arithmetic': 'intersection and witness computed exactly from supplied decimal JSON values',
              'data_use': 'observation partition only; saved historical selection checked separately',
              'sources_sha256': {p: sha(ROOT/p) for p in sources}, 'summary': summaries, 'records': rows}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()

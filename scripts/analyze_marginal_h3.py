#!/usr/bin/env python3
"""Post-hoc archived-scene conformal H3 study. No deployment selection."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from cora.reconfiguration.marginal_h3 import minimax_residual_bounds, calibrate_scene_scores, classify_test_score


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False); f.write('\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(Path('configs/prospective_final_v1.json').read_text())
    seeds = np.asarray(cfg['scene_seeds'], dtype=np.int64)
    if len(seeds) != 86 or len(set(seeds)) != len(seeds):
        raise ValueError('Expected 86 distinct campaign seeds')
    # Split scene identifiers without reading outcomes; one fixed split shared
    # across contexts for traceable paired seeds and no within-group overlap.
    shuffled = np.random.default_rng(86439109).permutation(seeds)
    calids, testids = shuffled[:68].tolist(), shuffled[68:].tolist()
    groups = [('jaxnav','isolated'),('jaxnav','shared'),('brasier','forecast_day'),('brasier','open_season')]
    protocol = {'stage':'post-hoc exploration on previously inspected data; not preregistered or confirmatory',
                'split_seed':86439109, 'calibration_ids':calids, 'test_ids':testids,
                'alpha_conformal_per_group':.0225, 'reference_delta_calibration_total':.005,
                'reference_delta_test_total':.005, 'groups':groups,
                'allocation':'conformal .09 across four groups, plus .005 calibration reference error; separately .005 to classify all test references',
                'reference_bound':'BRASIER bounded [0,1] Hoeffding, union across scenes, organizations and groups; JaxNav deterministic conditional on scene',
                'limitations':'exchangeability and valid numerical bounds required; no physical transitions; no deterministic bound for each scene',
                'code_sha256':{p:sha(Path(p)) for p in ['scripts/analyze_marginal_h3.py','src/cora/reconfiguration/marginal_h3.py']}}
    write(a.output/'protocol.json', protocol)
    files = {}
    for domain, context in groups:
        pattern = f'outputs/prospective_grid5000/cora-prospective-final-*/remote/output/{domain}/{context}/*/full/scene.json'
        for path in map(Path, glob.glob(pattern)):
            seed = int(path.parts[-3]); key = (domain,context,seed)
            if key in files:
                raise ValueError(f'duplicate scene {key}')
            files[key] = path
    expected = {(d,c,int(s)) for d,c in groups for s in seeds}
    if set(files) != expected:
        raise ValueError('Incomplete archived campaign')

    signatures = {}
    def score(domain, context, seed, partition):
        path = files[domain,context,seed]
        scene = json.loads(path.read_text())
        x = np.asarray(scene['features'],float)
        y = np.asarray(scene['reference_means'],float)
        signature = hashlib.sha256(json.dumps({'states':scene['states'],'features':scene['features']}, sort_keys=True).encode()).hexdigest()
        signature_key = (domain, context)
        if signature_key in signatures and signatures[signature_key] != signature:
            raise ValueError('Catalogue or features differ within a group')
        signatures[signature_key] = signature
        if domain == 'brasier':
            bank = path.parent/'raw_banks.npz'
            if sha(bank) != scene['metadata']['raw_banks_sha256']:
                raise ValueError('Bank integrity mismatch')
            with np.load(bank) as z:
                if not np.array_equal(z['reference_indices'], np.arange(len(y))):
                    raise ValueError('Reference catalogue incomplete')
                data = z['reference_normalized_return']
                if not np.all((0 <= data) & (data <= 1)) or not np.allclose(data.mean(axis=1), y):
                    raise ValueError('Reference bank mismatch or outside support')
                n = data.shape[1]
            scene_count = len(calids) if partition == 'calibration' else len(testids)
            delta_group = (.005/4)
            radius = math.sqrt(math.log(2*len(y)*scene_count/delta_group)/(2*n))
            radii = np.full(len(y), radius)
        else:
            if not scene['metadata']['reference_kind'].startswith('deterministic exact fixed-scene rollout'):
                raise ValueError('Unexpected JaxNav reference type')
            radii = np.zeros(len(y))
        val = minimax_residual_bounds(x, y, radii)
        val.update(seed=seed, scene_sha256=sha(path), reference_radius=float(radii[0]), catalogue_size=len(y))
        return val

    calibrations = {}
    cal_report = {}
    for d,c in groups:
        rows = [score(d,c,int(seed),'calibration') for seed in calids]
        obj = calibrate_scene_scores([str(s) for s in calids], [r['upper'] for r in rows], .0225)
        calibrations[d,c] = obj
        cal_report[f'{d}/{c}'] = {'n':obj.n, 'rank':obj.rank, 'threshold':obj.threshold if math.isfinite(obj.threshold) else None,
                                  'vacuous':not math.isfinite(obj.threshold), 'records':rows}
    # Persist all thresholds before reading any test-scene outcomes.
    write(a.output/'calibration.json', cal_report)
    test_report = {}
    for d,c in groups:
        rows = [score(d,c,int(seed),'test') for seed in testids]
        obj = calibrations[d,c]
        for row in rows:
            row['status'] = classify_test_score(obj,str(row['seed']),row)
        counts = {status:sum(r['status']==status for r in rows) for status in ('covered','violation','uncertain')}
        test_report[f'{d}/{c}'] = {'threshold':obj.threshold if math.isfinite(obj.threshold) else None,
                                  'n':len(rows), 'counts':counts, 'records':rows}
    write(a.output/'test.json', test_report)
    print(json.dumps({k:{'threshold':v['threshold'],'counts':v['counts']} for k,v in test_report.items()}, indent=2))


if __name__ == '__main__':
    main()

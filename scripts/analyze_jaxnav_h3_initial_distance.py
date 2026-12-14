"""Post-hoc JaxNav H3 rank diagnostic using initial positions only.

No evaluation scene, new rollout, intervention or coverage guarantee is used.
The cut was chosen after inspecting calibration covariates, so these observed
thresholds are exploratory even if a future frozen split could be calibrated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'outputs/jaxnav-deep-frozen-root-20261205'
RETRIEVED = ARCHIVE / 'outputs/jaxnav-deep-calibration-20261205/retrieved'
CONFIG = ROOT / 'configs/jaxnav_h3_initial_distance_exploratory_20261213_v1.json'
CALIBRATION = ARCHIVE / 'configs/jaxnav_deep_calibration_seal.json'
FINAL_SEAL = ARCHIVE / 'configs/jaxnav_deep_final_seal.json'
COST_AUDIT = ROOT / 'experiments/jaxnav_recorded_calibration_cost_20261212_v3/report.json'
PINNED = {
    CALIBRATION: '3094e34dd1c23c2a3e82f2553d3a898d182bcd40b36fe70ecda696f0eb95a341',
    FINAL_SEAL: 'ec81da3b7edffd5f958b21dd3e490f20f27e9d0591093ce2ed3ab7788595ae7e',
    COST_AUDIT: '1af169d5909c7253979bbbcc8903e1b3b39cde045afaa3de58f5da92db21b36a',
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def conformal_rank(scores, alpha: str) -> dict:
    """Fixed rank, using infinity as a JSON null when data are insufficient."""
    a = Fraction(alpha)
    values = [float(x) for x in scores]
    if not 0 < a < 1 or any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError('invalid calibration scores or alpha')
    rank = math.ceil((len(values) + 1) * (1 - a))
    return {'n': len(values), 'rank': rank,
            'threshold': sorted(values)[rank - 1] if rank <= len(values) else None}


def initial_distance(positions) -> float:
    """Intergroup distance from the six initial, not trajectory, positions."""
    x = np.asarray(positions, dtype=np.float64)
    if x.shape != (6, 2) or not np.isfinite(x).all():
        raise ValueError('invalid initial positions')
    return float(np.sqrt(np.min(np.sum((x[:3, None, :] - x[None, 3:, :]) ** 2, axis=-1))))


def summarize(rows, cut: float, alphas) -> dict:
    if not rows or not math.isfinite(cut) or cut <= 0:
        raise ValueError('invalid rows or distance cut')
    if (len({r['seed'] for r in rows}) != len(rows)
            or any(not math.isfinite(r['distance']) or r['distance'] < 0 for r in rows)):
        raise ValueError('duplicate scene or invalid distance')
    groups = {'near': [r for r in rows if r['distance'] <= cut],
              'far': [r for r in rows if r['distance'] > cut]}
    if any(not members for members in groups.values()):
        raise ValueError('empty group')
    out = {}
    for alpha in alphas:
        pooled = conformal_rank([r['score_upper'] for r in rows], alpha)
        stratified = {name: conformal_rank([r['score_upper'] for r in members], alpha)
                      for name, members in groups.items()}
        out[alpha] = {'pooled': pooled, 'stratified': stratified}
    return out


def read_records() -> tuple[list[dict], dict]:
    for path, digest in PINNED.items():
        if sha(path) != digest:
            raise ValueError(f'fingerprint mismatch: {path.name}')
    calibration = json.loads(CALIBRATION.read_text())
    final = json.loads(FINAL_SEAL.read_text())
    audit = json.loads(COST_AUDIT.read_text())
    seeds = calibration['assessment_seeds']
    scores = final['calibration_bounds']['shared']['scores_upper']
    if (len(seeds) != 80 or len(set(seeds)) != 80 or len(scores) != 80
            or final['calibration_seal_sha256'] != sha(CALIBRATION)
            or audit['inputs']['calibration_seal_sha256'] != sha(CALIBRATION)
            or audit['inputs']['final_seal_sha256'] != sha(FINAL_SEAL)
            or [u['seed'] for u in audit['units']] != seeds
            or audit['recomputed_calibration']['shared']['maximum_score_absolute_difference'] != 0):
        raise ValueError('calibration identity or score order mismatch')
    index = {}
    for unit in RETRIEVED.glob('*/units/jaxnav-*'):
        if not unit.is_dir() or unit.is_symlink():
            raise ValueError('unsafe unit path')
        seed = int(unit.name.removeprefix('jaxnav-'))
        if seed in index:
            raise ValueError('duplicate unit')
        index[seed] = unit
    if set(index) != set(seeds):
        raise ValueError('incomplete calibration cohort')
    rows = []
    for seed, score in zip(seeds, scores):
        unit = index[seed]
        status = json.loads((unit / 'status.json').read_text())
        manifest = json.loads((unit / 'manifest.json').read_text())['files']
        if (status['status'] != 'complete' or status['seed'] != seed
                or status['domain'] != 'jaxnav' or status['stage'] != 'assessment'
                or status['seal_sha256'] != sha(CALIBRATION)
                or status['protocol_sha256'] != calibration['protocol_sha256']
                or status['source_integrity_after_execution'] != 'verified'):
            raise ValueError('invalid historical unit status')
        relative = f'jaxnav_raw/shared_2/seed_{seed}/static.npz'
        record_relative = f'jaxnav_raw/shared_2/seed_{seed}/static_record.json'
        paths = [unit / relative, unit / record_relative]
        for path, name in zip(paths, (relative, record_relative)):
            if path.is_symlink() or not path.is_file() or sha(path) != manifest.get(name):
                raise ValueError('static artifact missing or modified')
        static_record = json.loads(paths[1].read_text())
        if static_record.get('files', {}).get('static.npz') != sha(paths[0]):
            raise ValueError('static record and manifest disagree')
        with np.load(paths[0], allow_pickle=False) as data:
            distance = initial_distance(data['initial_positions'])
        rows.append({'seed': seed, 'distance': distance, 'score_upper': float(score),
                     'static_sha256': sha(paths[0]), 'static_record_sha256': sha(paths[1])})
    return rows, {'calibration_seal_sha256': sha(CALIBRATION),
                  'final_seal_sha256': sha(FINAL_SEAL), 'cost_audit_sha256': sha(COST_AUDIT)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / 'experiments') or output.exists():
        raise ValueError('output must be a new path in experiments/')
    config = json.loads(CONFIG.read_text())
    if (config['context'] != 'shared' or config['distance_cut'] != 2.0
            or config['alphas'] != ['0.1', '0.04']):
        raise ValueError('unexpected exploratory protocol')
    rows, inputs = read_records()
    out = {'status': 'complete', 'protocol': config, 'config_sha256': sha(CONFIG),
           'script_sha256': sha(Path(__file__)), 'inputs': inputs,
           'summary': summarize(rows, config['distance_cut'], config['alphas']), 'rows': rows,
           'limitations': ['cut selected after inspecting calibration covariates; no confirmatory coverage',
                           'original score bounds use numerical LP tolerances',
                           'no final scene, adaptive selection or certificate evaluated',
                           'initial global positions and their access costs may not be available in deployment',
                           'local fingerprints do not attest historical provenance or chronology']}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(out, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(out['summary'], indent=2))


if __name__ == '__main__':
    main()

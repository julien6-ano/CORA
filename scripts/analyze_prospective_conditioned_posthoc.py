#!/usr/bin/env python3
"""Exploratory paired projection-LP comparison on archived prospective scenes.

This analysis was conceived after examining the campaign. It tests the same
public feature matrix, observations, box radii, structural bound, costs and
reachable targets as the archived affine selector. It does not establish H3 or
H4, or authorize deployment. Reference returns enter scoring only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from cora.reconfiguration.identified_set import identified_intervals

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "outputs/prospective_grid5000"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_one(path):
    path = Path(path)
    scene = json.loads(path.read_text())
    old = json.loads(path.with_name('result.json').read_text())
    # Projection must not receive reference values, even as optional arguments.
    means = np.asarray(scene['means'], dtype=float)
    radii = np.asarray(scene['radii'], dtype=float)
    costs = [float('inf') if c is None else c for c in scene['costs']]
    result = identified_intervals(scene['features'], scene['experiments'],
        means-radii, means+radii, costs, baseline=scene['baseline'],
        targets=scene['targets'], structural_bound=scene['structural_bound'],
        assumptions_established=False)
    affine = {row['target']: row for row in old['selection']['affine']['intervals']}
    common, strict, violations, differences = 0, 0, 0, []
    for row in result['intervals']:
        a = affine[row['target']]
        if row.get('lower') is None or a.get('lower') is None:
            continue
        common += 1
        low_diff = row['lower'] - a['lower']
        up_diff = a['upper'] - row['upper']
        # Numerical inclusion check, not an exact-arithmetic proof.
        tol = 1e-7 * (1 + max(abs(a['lower']), abs(a['upper'])))
        violations += low_diff < -tol or up_diff < -tol
        strict += low_diff > tol or up_diff > tol
        differences.append((a['upper']-a['lower'])-(row['upper']-row['lower']))
    chosen = result['suggested_index']
    old_choice = old['selection']['methods']['cora']
    # Scoring only, after both selections have been made.
    reference = np.asarray(scene['reference_means'])
    net = reference - np.asarray(costs)
    optimum = max(net[i] for i in scene['targets'])
    selected_gain = net[chosen] - reference[scene['baseline']]
    old_gain = net[old_choice] - reference[scene['baseline']]
    finite = [r for r in result['intervals'] if r.get('lower') is not None]
    point_coverage = all(r['lower']-1e-7 <= net[r['target']]-reference[scene['baseline']] <= r['upper']+1e-7 for r in finite)
    return {'domain': scene['domain'], 'context': scene['context'],
            'access': scene['metadata']['access'], 'seed': scene['scene_seed'],
            'status': result['status'], 'selected': chosen, 'affine_selected': old_choice,
            'untested': chosen not in scene['experiments'], 'abstained': chosen == scene['baseline'],
            'affine_untested': old_choice not in scene['experiments'],
            'affine_abstained': old_choice == scene['baseline'],
            'conditioned_regret_reference_point': float(optimum-net[chosen]),
            'affine_regret_reference_point': float(optimum-net[old_choice]),
            'conditioned_gain_reference_point': float(selected_gain),
            'affine_gain_reference_point': float(old_gain),
            'conditioned_harmful_reference_point': bool(selected_gain < -1e-8),
            'point_coverage_finite': point_coverage,
            'n_finite_conditioned': len(finite), 'n_common': common,
            'n_strict_narrower': strict, 'n_containment_violations': violations,
            'width_reduction_sum': float(sum(differences)),
            'reference_kind': scene['metadata'].get('reference_kind'),
            'source_scene': str(path.relative_to(ROOT)), 'source_scene_sha256': digest(path),
            'source_result_sha256': digest(path.with_name('result.json'))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit('Refusing to overwrite an existing output')
    shards = sorted(CAMPAIGN.glob('cora-prospective-final-20261205-s*/remote/output'))
    if len(shards) != 9:
        raise SystemExit('Nine source shards required')
    paths = []
    for shard in shards:
        manifest = json.loads((shard/'manifest.json').read_text())
        if manifest['status'] != 'complete':
            raise ValueError(f'Incomplete shard: {shard}')
        for path in sorted(shard.glob('*/*/*/*/scene.json')):
            for f in (path, path.with_name('result.json')):
                relative = str(f.relative_to(shard))
                if manifest['artifacts_sha256'].get(relative) != digest(f):
                    raise ValueError('Input digest mismatch: '+str(f))
            paths.append(path)
    if len(paths) != 688:
        raise ValueError(f'Expected 688 archived views, found {len(paths)}')
    started=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        records=list(executor.map(run_one, paths, chunksize=2))
    groups=defaultdict(list)
    for r in records:
        groups[(r['domain'], r['context'], r['access'])].append(r)
    summary={}
    for key, group in sorted(groups.items()):
        count=len(group)
        ncommon=sum(r['n_common'] for r in group)
        summary['/'.join(key)]={'n_scenes':count, 'statuses':dict(Counter(r['status'] for r in group)),
            'changed_choices':sum(r['selected'] != r['affine_selected'] for r in group),
            'conditioned_untested':sum(r['untested'] for r in group),
            'affine_untested':sum(r['affine_untested'] for r in group),
            'conditioned_abstentions':sum(r['abstained'] for r in group),
            'affine_abstentions':sum(r['affine_abstained'] for r in group),
            'conditioned_harmful_reference_point':sum(r['conditioned_harmful_reference_point'] for r in group),
            'mean_conditioned_regret_reference_point':float(np.mean([r['conditioned_regret_reference_point'] for r in group])),
            'mean_affine_regret_reference_point':float(np.mean([r['affine_regret_reference_point'] for r in group])),
            'point_coverage_finite_count':sum(r['point_coverage_finite'] for r in group),
            'common_target_intervals':ncommon, 'strictly_narrower_intervals':sum(r['n_strict_narrower'] for r in group),
            'numerical_containment_violations':sum(r['n_containment_violations'] for r in group),
            'mean_common_width_reduction':sum(r['width_reduction_sum'] for r in group)/ncommon if ncommon else None}
    args.output.mkdir(parents=True)
    report={'interpretation':'Post-hoc descriptive comparison; H3/H4 are not established in simulators; finite MC reference is not truth; no deployment authorization.',
            'source':'688 archived, checksum-verified prospective views; paired access and context',
            'source_hashes':{str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__), ROOT/'src/cora/reconfiguration/identified_set.py')},
            'python':platform.python_version(), 'numpy':np.__version__, 'scipy':scipy.__version__,
            'elapsed_seconds':time.monotonic()-started,'groups':summary}
    for name,obj in [('records.json',records),('report.json',report)]:
        (args.output/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    (args.output/'manifest.json').write_text(json.dumps({name:digest(args.output/name) for name in ('records.json','report.json')},indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__ == '__main__':
    main()

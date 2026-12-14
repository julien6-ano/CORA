#!/usr/bin/env python3
"""Freeze a genuinely fresh JaxNav cohort and analysis before simulation.

Inputs are a complete comparison specification and every decision/analysis
source needed to run it.  The historical H3 thresholds and the original
three-plan physical rollout protocol are copied unchanged from the audited
independent campaign; this is a new external-baseline cohort, not a new H3
calibration.  This file never opens new evaluation outputs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tarfile

from freeze_decision_probe_plans import new_seeds
from run_decision_probe_campaign import source_hashes

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/'outputs/jaxnav-deep-frozen-root-20261205/configs'
PREFIX = ROOT/'configs/external_baseline_jaxnav_v2'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as out:
        json.dump(obj, out, indent=2, allow_nan=False)
        out.write('\n')


def safe_source(value):
    p = Path(value)
    if not p.is_absolute():
        p = ROOT/p
    p = p.resolve(strict=True)
    if not p.is_relative_to(ROOT) or not p.is_file():
        raise ValueError(f'Analysis source outside workspace or not a file: {value}')
    return p


def freeze(spec_path, files, count):
    if type(count) is not int or count < 20:
        raise ValueError('At least 20 unique scenes are required for scene-level summaries')
    paths = [PREFIX.with_name(PREFIX.name+s) for s in ('_protocol.json', '_seal.json', '_analysis_snapshot.tar.gz')]
    if any(p.exists() for p in paths):
        raise FileExistsError('Refusing to overwrite an existing frozen cohort')
    spec_path = safe_source(spec_path)
    spec = json.loads(spec_path.read_text())
    comparisons = spec.get('analysis', {}).get('primary', {}).get('comparisons')
    if not isinstance(comparisons, list) or not comparisons:
        raise ValueError('The comparison specification must fix primary comparisons')
    if spec.get('cohort', {}).get('scenes_per_context_target') != count:
        raise ValueError('Sample size must match the comparison specification')
    analysis_paths = sorted(set([spec_path, Path(__file__).resolve(),
                                 ROOT/'scripts/external_baseline_jaxnav_grid5000.py',
                                 *[safe_source(f) for f in files]]))
    if len(analysis_paths) < 4:
        raise ValueError('At least one comparison analysis source must be supplied')
    old_protocol = OLD/'jaxnav_deep_final_protocol.json'
    old_seal = OLD/'jaxnav_deep_final_seal.json'
    protocol = json.loads(old_protocol.read_text())
    # Freeze all source and analysis bytes before drawing the new seed list.
    snapshot_path = paths[2]
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(snapshot_path, 'x:gz') as archive:
        for path in analysis_paths:
            archive.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
    frozen_analysis = {str(p.relative_to(ROOT)): digest(p) for p in analysis_paths}
    snapshot_digest = digest(snapshot_path)
    forbidden = set(json.loads((OLD/'jaxnav_deep_seedlist.json').read_text()))
    old = json.loads((OLD/'jaxnav_deep_precalibration.json').read_text())
    forbidden.update(old['calibration_seeds']); forbidden.update(old['final_seeds'])
    seeds = []
    while len(seeds) < count:
        for s in new_seeds(count-len(seeds)):
            if s not in forbidden:
                seeds.append(s); forbidden.add(s)
    if len(set(seeds)) != count:
        raise RuntimeError('Duplicate scene identity')
    protocol_path, seal_path = paths[:2]
    put(protocol_path, protocol)
    seal = {'format':'cora-external-baseline-jaxnav-v1',
            'created_utc':datetime.now(timezone.utc).isoformat(),
            'protocol':str(protocol_path.relative_to(ROOT)), 'protocol_sha256':digest(protocol_path),
            'source_hashes':source_hashes(),
            'assessment_seeds':seeds, 'assessment_seeds_by_domain':{'jaxnav':seeds},
            'analysis_sha256':digest(ROOT/'scripts/report_decision_probe_campaign.py'),
            'freezer_sha256':digest(ROOT/'scripts/freeze_decision_probe_assessment.py'),
            'comparison_spec':str(spec_path.relative_to(ROOT)), 'comparison_spec_sha256':digest(spec_path),
            'comparison_sources_sha256':frozen_analysis,
            'comparison_snapshot':str(snapshot_path.relative_to(ROOT)), 'comparison_snapshot_sha256':snapshot_digest,
            'previous_final_protocol_sha256':digest(old_protocol), 'previous_final_seal_sha256':digest(old_seal),
            'h3_calibration':'previously fixed 80-scene calibration per context; marginal and conditional on exchangeability',
            'restriction':'No adaptation of the frozen methods or analyses using final results; each selector sees only its own requested observations',
            'scene_identity_rule':'new_seeds excludes workspace config integers and archived scene identities; prior 280 JaxNav calibration/final IDs explicitly excluded',
            'n_final_scenes_per_context':count}
    put(seal_path, seal)
    print(json.dumps({'seal':str(seal_path.relative_to(ROOT)), 'seal_sha256':digest(seal_path),
                      'comparison_snapshot_sha256':snapshot_digest, 'n':count}, indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec', required=True, type=Path)
    p.add_argument('--analysis-file', action='append', default=[])
    p.add_argument('--n', type=int, default=200)
    a=p.parse_args(); freeze(a.spec, a.analysis_file, a.n)

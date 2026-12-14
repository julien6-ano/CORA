#!/usr/bin/env python3
"""Analyze new selectors against archived CORA choices, without changing them.

The input family is fixed separately from observations.  Scene bootstrap and
Hoeffding reference bounds remain conditional on their stated assumptions; all
results are post hoc because the original CORA cohort has already been seen.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from cora.reconfiguration.retrospective_analysis import summarize_comparison


def _hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _read(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def _key(row):
    return (row['domain'], row['context'], row['access'], row['scene_seed'])


def _family_key(row):
    return (row['domain'], row['context'], row['access'], row['method'])


def _integer(value, description):
    if type(value) is not int or value < 0:
        raise ValueError(f'{description} must be a nonnegative integer')
    return value


def _selector_records(path):
    payload = _read(path)
    records = payload.get('records')
    if not isinstance(records, list):
        raise ValueError('Selector input must contain a records list')
    if payload.get('format') == 'cora-retrospective-baseline-results-v1':
        return records
    if payload.get('format') != 'cora-retrospective-brasier-unit-v1':
        raise ValueError('Unknown selector result format')
    if (payload.get('equal_decision_budget') is not True or
        payload.get('original_decision_budget') != payload.get('new_decision_budget')):
        raise ValueError('A BRASIER pilot with a smaller budget is not a matched comparison')
    result = []
    for row in records:
        selector = {k: v for k, v in row.items() if k not in ('method', 'evaluation')}
        result.append({'domain': payload['domain'], 'context': payload['context'],
                       'access': payload['access'], 'scene_seed': payload['scene_seed'],
                       'method': row['method'], 'cora_selected': payload['original_cora_selected_index'],
                       'source_path': payload['provenance']['scene_path'],
                       'scene_sha256': payload['provenance']['scene_sha256'],
                       'run_seed': payload['run_seed'], 'selector': selector})
    return result


def _sources(results_path, manifest_path):
    manifest_path = Path(manifest_path).resolve()
    results_path = Path(results_path).resolve()
    manifest = _read(manifest_path)
    if manifest.get('status') != 'complete' or manifest.get('format') != 'cora-prospective-merged-v1':
        raise ValueError('A complete original merged manifest is required')
    if _hash(results_path) != manifest.get('artifact_sha256', {}).get(results_path.name):
        raise ValueError('Archived results do not match the original manifest')
    rows = _read(results_path)
    if not isinstance(rows, list) or len(rows) != manifest.get('results_count'):
        raise ValueError('Archived result count differs from the original manifest')
    lookup = {}
    for item in rows:
        e = item['evaluation']
        key = _key(e)
        if key in lookup or item['selection']['methods']['cora'] != e['methods']['cora']:
            raise ValueError('Duplicated scene or inconsistent original CORA result')
        lookup[key] = e
    shards = []
    for entry in manifest['shards']:
        root = Path(entry['path']).resolve()
        shard_manifest = root / 'manifest.json'
        if _hash(shard_manifest) != entry['manifest_sha256']:
            raise ValueError('Original shard manifest hash differs from merged manifest')
        shard = _read(shard_manifest)
        if shard.get('status') != 'complete':
            raise ValueError('Original shard is incomplete')
        shards.append((root, shard['artifacts_sha256']))
    if not shards:
        raise ValueError('Original shard manifest list is empty')
    return lookup, shards


def _scene(record, shards):
    path = Path(record['source_path']).resolve()
    matches = [(root, artifacts) for root, artifacts in shards if path.is_relative_to(root)]
    if len(matches) != 1 or path.name != 'scene.json':
        raise ValueError('Scene path does not identify a unique archived shard scene')
    root, artifacts = matches[0]
    relative = str(path.relative_to(root))
    scene_hash = _hash(path)
    if scene_hash != record['scene_sha256'] or scene_hash != artifacts.get(relative):
        raise ValueError('Scene hash differs from archived shard or selector record')
    scene = _read(path)
    key = (scene['domain'], scene['context'], scene['metadata']['access'], scene['scene_seed'])
    if key != _key(record):
        raise ValueError('Scene and selector identities differ')
    return scene, path, root, artifacts


def _reference(scene, scene_path, root, artifacts, alpha_per_mean):
    means = np.asarray(scene['reference_means'], dtype=float)
    if means.ndim != 1 or not means.size or not np.isfinite(means).all():
        raise ValueError('Invalid reference values')
    if scene['domain'] == 'jaxnav':
        radius = np.asarray(scene['metadata'].get('reference_radii'), dtype=float)
        if radius.shape != means.shape or np.any(radius != 0):
            raise ValueError('JaxNav deterministic reference radii must be zero')
        return means, means.copy(), means.copy()
    if scene['domain'] != 'brasier' or alpha_per_mean is None:
        raise ValueError('A simultaneous reference allocation is required for BRASIER')
    bank_path = scene_path.parent / 'raw_banks.npz'
    relative = str(bank_path.relative_to(root))
    bank_hash = _hash(bank_path)
    if bank_hash != artifacts.get(relative) or bank_hash != scene['metadata']['raw_banks_sha256']:
        raise ValueError('BRASIER reference bank hash does not match the archive')
    seeds = scene['seeds']
    reference_keys = seeds['reference']
    if (not isinstance(reference_keys, list) or not reference_keys or
        any(type(k) is not int or not 0 <= k < 2**32 for k in reference_keys) or
        len(set(reference_keys)) != len(reference_keys)):
        raise ValueError('BRASIER reference episode keys must be distinct integers')
    for name in ('development', 'calibration', 'observations'):
        keys = seeds.get(name, [])
        if not isinstance(keys, list) or set(keys) & set(reference_keys):
            raise ValueError('BRASIER reference keys overlap another data partition')
    with np.load(bank_path, allow_pickle=False) as raw:
        indices = np.asarray(raw['reference_indices'])
        data = np.asarray(raw['reference_normalized_return'], dtype=float)
    if (indices.shape != (len(means),) or not np.array_equal(indices, np.arange(len(means))) or
        data.shape != (len(means), len(reference_keys)) or not np.isfinite(data).all() or
        np.any(data < 0) or np.any(data > 1) or
        not np.allclose(data.mean(axis=1), means, rtol=0, atol=1e-12)):
        raise ValueError('BRASIER reference samples or means are invalid')
    # Union bound across every reference mean in every scene of the fixed
    # comparison family; dependence across organizations is permitted.
    radius = np.sqrt(np.log(2.0 / alpha_per_mean) / (2 * data.shape[1]))
    return means, np.maximum(0., means - radius), np.minimum(1., means + radius)


def analyze(records_paths, results_path, manifest_path, family_path, *, seed=8193, repetitions=5000):
    if isinstance(records_paths, (str, Path)):
        records_paths = [records_paths]
    records_paths = [Path(path) for path in records_paths]
    if not records_paths or len({p.resolve() for p in records_paths}) != len(records_paths):
        raise ValueError('At least one distinct selector result file is required')
    family_path = Path(family_path)
    source, shards = _sources(results_path, manifest_path)
    family = _read(family_path)
    if family.get('format') != 'cora-retrospective-family-v1':
        raise ValueError('Expected fixed retrospective family format')
    comparisons = family.get('comparisons')
    if not isinstance(comparisons, list) or not comparisons:
        raise ValueError('The fixed family must contain at least one comparison')
    family_keys = [_family_key(row) for row in comparisons]
    if len(set(family_keys)) != len(family_keys) or any(not all(isinstance(s, str) and s for s in key) for key in family_keys):
        raise ValueError('Comparison entries must be distinct nonempty names')
    alpha_scene = float(family.get('alpha_scene', 0.04))
    alpha_reference = float(family.get('alpha_reference', 0.01))
    if not 0 < alpha_scene < 1 or not 0 < alpha_reference < 1 or alpha_scene + alpha_reference >= 1:
        raise ValueError('Invalid family error budgets')
    _integer(seed, 'Bootstrap seed')
    if type(repetitions) is not int or repetitions < 1000:
        raise ValueError('At least 1000 bootstrap repetitions required')
    expected = {}
    for fk in family_keys:
        group = fk[:3]
        expected[fk] = {key for key in source if key[:3] == group}
        if not expected[fk]:
            raise ValueError('A fixed family comparison has no archived source cohort')
    # Count the complete planned family, not only the records that succeeded or
    # happened to be available. Repeated methods reuse a scene's references.
    all_scenes = set().union(*expected.values())
    reference_means_count = sum(_integer(source[k]['C1']['target_count'], 'Target count')
                                for k in all_scenes if k[0] == 'brasier')
    if any(k[0] == 'brasier' and source[k]['C1']['target_count'] < 1 for k in all_scenes):
        raise ValueError('BRASIER target counts must be positive')
    alpha_per_mean = alpha_reference / reference_means_count if reference_means_count else None
    records = [row for path in records_paths for row in _selector_records(path)]
    groups = defaultdict(list)
    seen = set()
    cache = {}
    for record in records:
        fk = _family_key(record)
        key = _key(record)
        unique = (fk, key)
        if fk not in expected or key not in expected[fk] or unique in seen:
            raise ValueError('Selector record is duplicate or outside the fixed family')
        seen.add(unique)
        if key not in cache:
            scene, path, root, artifacts = _scene(record, shards)
            means, lo, hi = _reference(scene, path, root, artifacts, alpha_per_mean)
            if source[key]['C1']['target_count'] != len(scene['targets']):
                raise ValueError('Scene target count differs from archived result')
            costs = np.asarray(scene['costs'], dtype=float)
            if costs.shape != means.shape or not np.isfinite(costs).all() or np.any(costs < 0):
                raise ValueError('Invalid organization costs')
            mask = np.zeros(len(means), dtype=bool)
            target_ids = scene['targets']
            if (not isinstance(target_ids, list) or not target_ids or len(set(target_ids)) != len(target_ids) or
                any(type(i) is not int or not 0 <= i < len(means) for i in target_ids)):
                raise ValueError('Invalid deployment targets')
            mask[target_ids] = True
            cache[key] = (scene, path, record['scene_sha256'], means, lo, hi, costs, mask)
        scene, path, scene_hash, means, lo, hi, costs, mask = cache[key]
        if Path(record['source_path']).resolve() != path or record['scene_sha256'] != scene_hash:
            raise ValueError('The same scene cannot have inconsistent selector sources')
        cora = _integer(record['cora_selected'], 'CORA choice')
        if cora != source[key]['methods']['cora']:
            raise ValueError('Selector record does not match archived CORA choice')
        selector = record['selector']
        if selector.get('status') not in ('ok', 'failed'):
            raise ValueError('Unknown selector status')
        selected = _integer(selector['selected_index'], 'Baseline choice')
        baseline = _integer(scene['baseline'], 'Status quo')
        if selector['status'] == 'failed' and selected != baseline:
            raise ValueError('A failed selector must fall back to the status quo')
        budget = scene['metadata']['prefix'] if key[0] == 'jaxnav' else scene['metadata']['budget']
        if type(budget) is not int or selector.get('budget') != budget:
            raise ValueError('Selector budget differs from archived CORA decision budget')
        if key[0] == 'brasier':
            from cora.reconfiguration.retrospective_baselines import fresh_brasier_keys
            # Validate the declared fresh key schedule independently of the
            # reference partitions. The simulator execution itself is audited
            # through the run's source and log provenance.
            fresh_brasier_keys(scene, _integer(record['run_seed'], 'BRASIER run seed'), budget)
        queries = selector.get('queries')
        if not isinstance(queries, list) or len(queries) > budget:
            raise ValueError('Selector queries exceed archived decision budget')
        for step, query in enumerate(queries):
            if (query.get('step') != step or type(query.get('index')) is not int or
                query['index'] not in scene['accessible'] or
                not isinstance(query.get('value'), (int, float)) or not np.isfinite(query['value'])):
                raise ValueError('Selector query violates order, access or finite-feedback requirements')
        for name in ('wall_seconds', 'cpu_seconds'):
            value = selector.get(name)
            if not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
                raise ValueError('Selector timing must be finite and nonnegative')
        groups[fk].append({'key': key, 'selector': selector, 'cora': cora, 'selected': selected,
                           'baseline': baseline, 'scene': scene, 'mean': means, 'lo': lo,
                           'hi': hi, 'costs': costs, 'targets': mask})
    results = []
    for index, fk in enumerate(family_keys):
        entries = sorted(groups[fk], key=lambda x: x['key'][3])
        available = {item['key'] for item in entries}
        missing = sorted(key[3] for key in expected[fk] - available)
        row = dict(zip(('domain', 'context', 'access', 'method'), fk))
        row.update({'expected_scenes': len(expected[fk]), 'recorded_scenes': len(entries),
                    'missing_scene_seeds': missing, 'complete_cohort': not missing,
                    'failures': sum(e['selector']['status'] == 'failed' for e in entries),
                    'failure_reasons': dict(Counter(e['selector'].get('exception_type') or 'unspecified'
                                                    for e in entries if e['selector']['status'] == 'failed')),
                    'comparison': None})
        if entries:
            arrays = lambda name: np.asarray([e[name] for e in entries])
            result = summarize_comparison(arrays('mean'), arrays('lo'), arrays('hi'), arrays('costs'),
                                          arrays('targets'), arrays('cora'), arrays('selected'), arrays('baseline'),
                                          family_size=len(family_keys), seed=seed + index,
                                          repetitions=repetitions, alpha_scene=alpha_scene,
                                          alpha_reference=alpha_reference)
            result['methods']['cora']['untested_selection_count'] = sum(
                e['cora'] != e['baseline'] and e['cora'] not in e['scene']['experiments'] for e in entries)
            result['methods']['baseline']['untested_selection_count'] = sum(
                e['selected'] != e['baseline'] and e['selected'] not in {q['index'] for q in e['selector']['queries']}
                for e in entries)
            result['methods']['baseline']['mean_queries'] = float(np.mean([len(e['selector']['queries']) for e in entries]))
            result['methods']['baseline']['mean_wall_seconds'] = float(np.mean([e['selector']['wall_seconds'] for e in entries]))
            result['methods']['baseline']['mean_cpu_seconds'] = float(np.mean([e['selector']['cpu_seconds'] for e in entries]))
            if missing:
                result['paired_interval']['scene_bootstrap_interval'] = None
                result['paired_interval']['interval_status'] = 'withheld_incomplete_cohort'
                result['scope'] += '; incomplete cohort: descriptive only'
            row['comparison'] = result
        results.append(row)
    return {'format': 'cora-retrospective-analysis-v1',
            'scope': 'post-hoc comparisons; retained failures use status-quo fallback; no causal or prospective claim',
            'reference_scope': ('BRASIER simultaneous Hoeffding bounds use [0,1] support and independent episodes within '
                                'each territory; these assumptions and numerical support are not established by this analysis. '
                                'JaxNav is treated as deterministic on the fixed scene.'),
            'source_hashes': {'records': {str(p): _hash(p) for p in records_paths}, 'family': _hash(family_path),
                              'archived_results': _hash(results_path), 'archived_manifest': _hash(manifest_path)},
            'family_size': len(family_keys), 'alpha_scene': alpha_scene, 'alpha_reference': alpha_reference,
            'reference_means_in_full_family': reference_means_count, 'reference_alpha_per_mean': alpha_per_mean,
            'bootstrap_seed': seed, 'bootstrap_repetitions': repetitions, 'comparisons': results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, nargs='+', required=True)
    parser.add_argument('--results', type=Path, required=True, help='Original merged results.json')
    parser.add_argument('--manifest', type=Path, required=True, help='Original merged manifest.json')
    parser.add_argument('--family', type=Path, required=True, help='Fixed post-hoc comparison family JSON')
    parser.add_argument('--output', type=Path, required=True, help='New output JSON; existing files are not overwritten')
    parser.add_argument('--seed', type=int, default=8193)
    parser.add_argument('--repetitions', type=int, default=5000)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    manifest = _read(args.manifest)
    protected = [Path(args.manifest).resolve().parent]
    protected.extend(Path(entry['path']).resolve() for entry in manifest['shards'])
    if any(output.is_relative_to(root) for root in protected):
        raise ValueError('Analysis output cannot be placed in archived input directories')
    result = analyze(args.records, args.results, args.manifest, args.family,
                     seed=args.seed, repetitions=args.repetitions)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f"Analyzed {len(result['comparisons'])} post-hoc comparisons: {args.output}")


if __name__ == '__main__':
    main()

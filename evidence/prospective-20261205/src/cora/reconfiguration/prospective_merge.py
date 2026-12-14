"""Verify and merge immutable prospective final-study shards.

Only complete shards with the exact frozen protocol, scientific sources and
full, hashed artifacts are accepted. Partial/failed attempts remain separate.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .prospective import aggregate
from .prospective_report import report


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def _identity(item):
    row = item.get("evaluation", {})
    if row.get("format") != "cora-prospective-result-v1":
        raise ValueError("Invalid detailed evaluation record")
    return row.get("domain"), row.get("context"), row.get("scene_seed"), row.get("access")


def _expected_family(cfg):
    entries = []
    for domain in ("jaxnav", "brasier"):
        dc = cfg[domain]
        prefix = dc["prefix"] if domain == "jaxnav" else dc["experiment_count"]
        budget = None if domain == "jaxnav" else prefix * dc["observation_repetitions"]
        for context in dc["contexts"]:
            for access in cfg["access"]:
                entries.append({"domain": domain, "context": context, "access": access, "prefix": prefix,
                                "budget": budget, "comparator": "best_observed"})
    return entries


def _entries(values):
    return [json.dumps(v, sort_keys=True, separators=(",", ":")) for v in values]


def merge(config_path, shard_paths, destination):
    """Merge after validating every input, and create a new destination once.

    The inputs are not modified; interrupted shard attempts are never resumed or
    silently ignored. Caller supplies precisely one complete attempt per index.
    """
    config_path, destination = Path(config_path).resolve(), Path(destination).resolve()
    cfg = _read(config_path)
    if cfg.get("stage") != "final" or cfg.get("format") != "cora-prospective-campaign-v1":
        raise ValueError("A frozen final protocol is required")
    roots = [Path(p).resolve() for p in shard_paths]
    if not roots or len(roots) != len(set(roots)):
        raise ValueError("Distinct shard directories are required")
    if any(destination == p or destination.is_relative_to(p) or p.is_relative_to(destination) for p in roots):
        raise ValueError("Output and inputs must not overlap")
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")
    seeds = cfg["scene_seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Invalid frozen scene seeds")
    family = cfg.get("primary_analysis", {}).get("family")
    expected_family = _expected_family(cfg)
    if not isinstance(family, list) or sorted(_entries(family)) != sorted(_entries(expected_family)):
        raise ValueError("Primary family must contain every planned CORA versus best observed comparison exactly once")
    config_sha = _hash(config_path)
    expected_sources = cfg.get("final_source_sha256")
    if not isinstance(expected_sources, dict) or not expected_sources:
        raise ValueError("Frozen scientific source fingerprints are required")
    manifests = []
    for root in roots:
        manifest_path = root / "manifest.json"
        manifest = _read(manifest_path)
        if manifest.get("status") != "complete":
            raise ValueError(f"Shard is not complete: {root}")
        if manifest.get("config_sha256") != config_sha or manifest.get("config") != cfg:
            raise ValueError("Shard protocol differs from the frozen final protocol")
        if manifest.get("source_sha256") != expected_sources:
            raise ValueError("Shard source fingerprints differ from the frozen final protocol")
        shard = manifest.get("shard")
        if (not isinstance(shard, dict) or set(shard) != {"index", "count", "scene_seeds"}
                or type(shard["index"]) is not int or type(shard["count"]) is not int
                or not 1 <= shard["count"] <= len(seeds) or not 0 <= shard["index"] < shard["count"]
                or shard["scene_seeds"] != seeds[shard["index"]::shard["count"]]):
            raise ValueError("Invalid shard index, count or partition")
        paths = list(root.rglob("*"))
        if any(path.is_symlink() for path in paths):
            raise ValueError("Shard symlinks are not allowed")
        actual = {str(p.relative_to(root)): _hash(p) for p in paths if p.is_file() and p != root / "manifest.json"}
        if not actual or actual != manifest.get("artifacts_sha256"):
            raise ValueError(f"Shard artifacts differ from recorded hashes: {root}")
        manifests.append((shard["index"], root, manifest, _hash(manifest_path)))
    counts = {m[2]["shard"]["count"] for m in manifests}
    if len(counts) != 1 or len(manifests) != next(iter(counts)) or {m[0] for m in manifests} != set(range(next(iter(counts)))):
        raise ValueError("One and only one complete shard for every index is required")
    manifests.sort()
    combined, calibrated_combined, controlled = [], [], None
    for index, root, manifest, manifest_hash in manifests:
        shard_seeds = manifest["shard"]["scene_seeds"]
        expected = {(domain, context, seed, access) for domain in ("jaxnav", "brasier")
                    for context in cfg[domain]["contexts"] for seed in shard_seeds for access in cfg["access"]}
        results = _read(root / "results.json")
        keys = [_identity(item) for item in results]
        if (len(keys) != len(expected) or set(keys) != expected
                or manifest.get("completed_analyses") != len(expected)):
            raise ValueError("Shard results have missing, duplicate or unplanned scene groups")
        for item, key in zip(results, keys):
            domain, context, seed, access = key
            folder = root / domain / context / str(seed) / access
            scene = _read(folder / "scene.json")
            if _read(folder / "result.json") != item:
                raise ValueError("Combined and per-scene results differ")
            if (scene.get("domain"), scene.get("context"), scene.get("scene_seed"), scene.get("metadata", {}).get("access")) != key:
                raise ValueError("Scene identity does not match its result")
            row = item["evaluation"]
            dc = cfg[domain]
            prefix = dc["prefix"] if domain == "jaxnav" else dc["experiment_count"]
            budget = None if domain == "jaxnav" else prefix*dc["observation_repetitions"]
            if row.get("prefix") != prefix or row.get("budget") != budget:
                raise ValueError("Shard group prefix or budget differs from frozen protocol")
            if domain == "brasier":
                if scene.get("metadata", {}).get("raw_banks_sha256") != _hash(folder / "raw_banks.npz"):
                    raise ValueError("BRASIER raw bank hash mismatch")
            else:
                seal = root / "jaxnav_raw" / f"{context}_2" / f"seed_{seed}" / "COMPLETED.json"
                if scene.get("metadata", {}).get("source_scene_seal_sha256") != _hash(seal):
                    raise ValueError("JaxNav source scene seal hash mismatch")
        calibrated = _read(root / "calibrated_results.json")
        ck = [_identity(item) for item in calibrated]
        expected_calibrated = {k for k in expected if k[0] == "brasier"}
        if len(ck) != len(expected_calibrated) or set(ck) != expected_calibrated:
            raise ValueError("Exploratory calibrated results have missing or duplicate scenes")
        for item, key in zip(calibrated, ck):
            domain, context, seed, access = key
            if (_read(root / domain / context / str(seed) / access / "calibrated_result.json") != item
                    or item["evaluation"].get("calibration_sha256") != cfg["secondary_calibration"]["calibration_sha256"]):
                raise ValueError("Calibrated result or its frozen calibration differs")
        controls_exist = (root / "controlled_results.json").exists() or (root / "controlled_report.json").exists()
        if (index == 0) != controls_exist:
            raise ValueError("Controlled scenarios must exist only on shard zero")
        if index == 0:
            controlled = _read(root / "controlled_results.json")
            ctrl_cfg = cfg["controlled"]
            expected_ctrl = {(context, seed) for context in ("valid", "stress")
                             for seed in range(ctrl_cfg["master_seed"], ctrl_cfg["master_seed"]+ctrl_cfg["count"])}
            controls = [(r.get("evaluation", {}).get("context"), r.get("evaluation", {}).get("scene_seed")) for r in controlled]
            if (len(controls) != len(expected_ctrl) or set(controls) != expected_ctrl
                    or any(r.get("evaluation", {}).get("domain") != "controlled" for r in controlled)):
                raise ValueError("Controlled scenarios are incomplete or duplicated")
            if _read(root / "controlled_report.json").get("format") != "cora-prospective-report-v1":
                raise ValueError("Invalid controlled report")
        combined.extend(results)
        calibrated_combined.extend(calibrated)
    # All checks precede destination creation; individual inputs are immutable.
    primary_report = report(combined, family=family,
                            bootstrap_seed=cfg["primary_analysis"].get("bootstrap_seed", 370041),
                            bootstrap_repetitions=cfg["primary_analysis"].get("bootstrap_repetitions", 5000))
    secondary_report = report(calibrated_combined)
    controls_report = report(controlled)
    summary = aggregate(combined)
    destination.mkdir(parents=True, exist_ok=False)
    try:
        for name, value in (("results.json", combined), ("summary.json", summary), ("report.json", primary_report),
                            ("calibrated_results.json", calibrated_combined), ("calibrated_report.json", secondary_report),
                            ("controlled_results.json", controlled), ("controlled_report.json", controls_report)):
            _write(destination / name, value)
        output = {"format": "cora-prospective-merged-v1", "status": "complete", "config": cfg,
                  "config_sha256": config_sha, "source_sha256": expected_sources,
                  "shards": [{"index": i, "path": str(root), "manifest_sha256": h} for i, root, _, h in manifests],
                  "results_count": len(combined), "calibrated_results_count": len(calibrated_combined),
                  "controlled_results_count": len(controlled),
                  "primary_family_size": len(family),
                  "artifact_sha256": {p.name: _hash(p) for p in destination.iterdir() if p.is_file()}}
        _write(destination / "manifest.json", output)
    except BaseException:
        # Preserve any incomplete output; it cannot be mistaken for a sealed run.
        raise
    return output

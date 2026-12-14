"""Run a frozen prospective pilot with isolated public and reference inputs.

Each destination is new and immutable. No historical results are loaded.
The final study needs its own pre-specified protocol after the pilot.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def external_brasier_directory():
    """Use the explicit checkout first, then the bundled simulator, if present."""
    explicit = os.environ.get("CORA_BRASIER_DIR")
    if explicit:
        return explicit
    bundled = ROOT / "dependencies/BRASIER"
    return str(bundled) if bundled.is_dir() else None


def sources(*, legacy=False):
    paths = [ROOT / "pyproject.toml", ROOT / "requirements-lock.txt", Path(__file__).resolve(),
             ROOT / "scripts/generate_icaps_conditioned_values.py",
             ROOT / "scripts/freeze_prospective_final.py", ROOT / "scripts/merge_prospective_campaign.py"]
    external_brasier = None if legacy else external_brasier_directory()
    folders = ["src/cora", "third_party/JaxMARL/jaxmarl"]
    if not external_brasier:
        # Preserve the source key names and strict checks of historical seals.
        paths.extend([ROOT / "third_party/brasier/pyproject.toml",
                      ROOT / "third_party/brasier/CORA_PROVENANCE.json"])
        folders.append("third_party/brasier/src")
    for folder in folders:
        paths.extend((ROOT / folder).rglob("*.py"))
    result = {str(p.relative_to(ROOT)): sha256(p) for p in sorted(set(paths))}
    if external_brasier:
        from cora.reconfiguration.brasier_external import load_external_brasier

        # Verify the engine before recording its hashes. The different prefix
        # makes this provenance distinct from the original frozen snapshot.
        load_external_brasier(external_brasier)
        external = Path(external_brasier).expanduser().resolve()
        simulator = external / "src/brasier"
        result.update({"external/BRASIER/" + p.relative_to(external).as_posix(): sha256(p)
                       for p in sorted(simulator.rglob("*.py"))})
        result["external/BRASIER/pyproject.toml"] = sha256(external / "pyproject.toml")
        if not (ROOT / "third_party/JaxMARL/jaxmarl/__init__.py").is_file():
            raise FileNotFoundError("Initialize the JaxMARL Git submodule before running a pilot")
    return result


def shard_seeds(cfg, shard_index=None, shard_count=None):
    """Select a stable seed partition, leaving the frozen config untouched."""
    if (shard_index is None) != (shard_count is None):
        raise ValueError("Specify both shard index and shard count")
    if cfg["stage"] != "final":
        if shard_index is not None:
            raise ValueError("Sharding is available only for final evaluations")
        return cfg["scene_seeds"], None
    index = 0 if shard_index is None else shard_index
    count = 1 if shard_count is None else shard_count
    if (type(index) is not int or type(count) is not int or count < 1
            or count > len(cfg["scene_seeds"]) or not 0 <= index < count):
        raise ValueError("Shard index/count must define a nonempty seed partition")
    seeds = cfg["scene_seeds"][index::count]
    return seeds, {"index": index, "count": count, "scene_seeds": seeds}


def run(config_path, destination, pilot_manifest=None, shard_index=None, shard_count=None):
    config_path, destination = Path(config_path).resolve(), Path(destination).resolve()
    cfg = json.loads(config_path.read_text())
    if cfg.get("format") != "cora-prospective-campaign-v1" or cfg.get("stage") not in ("pilot", "final"):
        raise ValueError("An explicitly frozen pilot or final protocol is required")
    if cfg["stage"] == "final" and os.environ.get("CORA_BRASIER_DIR"):
        raise ValueError("Historical final seals cannot be replayed with an external BRASIER checkout")
    if cfg["stage"] == "pilot" and not os.environ.get("CORA_BRASIER_DIR"):
        bundled = external_brasier_directory()
        if bundled:
            # Physical adapters and child processes use the same verified tree.
            os.environ["CORA_BRASIER_DIR"] = bundled
    seeds = cfg["scene_seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("Independent scene seeds must be unique nonnegative integers")
    if set(cfg["access"]) != {"full", "restricted"}:
        raise ValueError("Both declared access conditions are required")
    if cfg["stage"] == "final":
        if pilot_manifest is None:
            raise ValueError("Final evaluation requires the completed pilot manifest")
        pilot_path = Path(pilot_manifest).resolve()
        pilot = json.loads(pilot_path.read_text())
        if (pilot.get("status") != "complete" or pilot.get("config", {}).get("stage") != "pilot"
                or sha256(pilot_path) != cfg.get("pilot_manifest_sha256")):
            raise ValueError("Final protocol must identify an unchanged completed pilot")
        if set(seeds) & set(pilot["config"]["scene_seeds"]):
            raise ValueError("Pilot and final scene seeds overlap")
        if not cfg.get("primary_analysis") or not cfg.get("sample_size_basis"):
            raise ValueError("Final primary analysis and sample-size basis must be prespecified")
        if cfg.get("final_source_sha256") != sources(legacy=True):
            raise ValueError("Scientific sources differ from the frozen final protocol")
        if cfg.get("secondary_calibration", {}).get("pilot_manifest_sha256") != cfg["pilot_manifest_sha256"]:
            raise ValueError("Exploratory calibration must be frozen from the declared pilot")
    seeds, shard = shard_seeds(cfg, shard_index, shard_count)
    destination.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    legacy_sources = cfg["stage"] == "final"
    manifest = {"config": cfg, "config_sha256": sha256(config_path), "source_sha256": sources(legacy=legacy_sources),
                "status": "running", "platform": platform.platform(), "python": sys.version,
                "command": sys.argv, "shard": shard,
                "disclaimer": "conditional simulator assessment; H3 remains assumed"}
    write_json(destination / "manifest.json", manifest)
    results = []
    calibrated_results = []
    try:
        jaxcfg = cfg["jaxnav"]
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT / "third_party/JaxMARL"), env.get("PYTHONPATH", "")])
        command = [sys.executable, str(ROOT / "scripts/generate_icaps_conditioned_values.py"),
                   "--output", str(destination / "jaxnav_raw"), "--blocks", "2", "--scenes", *jaxcfg["contexts"],
                   "--seeds", *map(str, seeds), "--batch", "4", "--horizon", str(jaxcfg["horizon"]),
                   "--gamma", str(jaxcfg["gamma"]), "--role", cfg["stage"]]
        with (destination / "jaxnav.log").open("w") as log:
            subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        from cora.reconfiguration.prospective import analyze_scene, aggregate, compare_design_information
        from cora.reconfiguration.prospective_designs import jaxnav_designs, brasier_designs
        from cora.reconfiguration.prospective_report import report
        from cora.reconfiguration.prospective_assumptions import diagnose_h3
        from cora.reconfiguration.prospective_controlled import run_controlled
        from cora.reconfiguration.prospective_calibrated import evaluate_calibrated
        from cora.reconfiguration.prospective_jaxnav import scene_from_record
        from cora.reconfiguration.prospective_brasier import build_scene, write_scene
        for context in jaxcfg["contexts"]:
            for seed in seeds:
                raw = destination / "jaxnav_raw" / f"{context}_2" / f"seed_{seed}"
                for access in cfg["access"]:
                    scene = scene_from_record(raw, access=access, prefix=jaxcfg["prefix"],
                                              structural_bound=jaxcfg["structural_bounds"][context])
                    result = analyze_scene(scene)
                    result["evaluation"]["H3_diagnostic"] = diagnose_h3(
                        scene["features"], scene["reference_means"], scene["structural_bound"],
                        scene["metadata"].get("reference_radii"))
                    smaller = scene_from_record(raw, access=access, prefix=4,
                                                structural_bound=jaxcfg["structural_bounds"][context])
                    addition, repetition = jaxnav_designs(smaller, scene)
                    result["design_comparison"] = compare_design_information(addition, repetition)
                    out = destination / "jaxnav" / context / str(seed) / access
                    out.mkdir(parents=True)
                    write_json(out / "scene.json", scene)
                    write_json(out / "result.json", result)
                    results.append(result)
                    print(f"Complete jaxnav/{context}/{seed}/{access}", flush=True)
        bc = cfg["brasier"]
        for context in bc["contexts"]:
            for seed in seeds:
                for access in cfg["access"]:
                    kw = {k: v for k, v in bc.items() if k != "contexts"}
                    scene, raw = build_scene(context, seed, access=access, **kw)
                    out = destination / "brasier" / context / str(seed) / access
                    write_scene(out, scene, raw)
                    result = analyze_scene(scene)
                    result["evaluation"]["H3_diagnostic"] = diagnose_h3(
                        scene["features"], scene["reference_means"], scene["structural_bound"],
                        scene["metadata"].get("reference_radii"))
                    addition, repetition = brasier_designs(scene, raw)
                    result["design_comparison"] = compare_design_information(addition, repetition)
                    write_json(out / "result.json", result)
                    results.append(result)
                    if cfg["stage"] == "final":
                        calibrated = evaluate_calibrated(scene, cfg["secondary_calibration"])
                        write_json(out / "calibrated_result.json", calibrated)
                        calibrated_results.append(calibrated)
                    print(f"Complete brasier/{context}/{seed}/{access}", flush=True)
        write_json(destination / "results.json", results)
        write_json(destination / "summary.json", aggregate(results))
        family = cfg.get("primary_analysis", {}).get("family") if cfg["stage"] == "final" else None
        shard_report = report(results, family=family)
        if shard is not None and shard["count"] > 1:
            shard_report["interim_shard_only"] = True
            shard_report["limitations"].append("Partial shard report only; use the verified merged report for the planned primary analysis.")
        write_json(destination / "report.json", shard_report)
        if shard is None or shard["index"] == 0:
            controlled = run_controlled(cfg["controlled"]["count"], cfg["controlled"]["master_seed"])
            write_json(destination / "controlled_results.json", controlled)
            write_json(destination / "controlled_report.json", report(controlled))
        if calibrated_results:
            write_json(destination / "calibrated_results.json", calibrated_results)
            write_json(destination / "calibrated_report.json", report(calibrated_results))
        if sources(legacy=legacy_sources) != manifest["source_sha256"]:
            raise RuntimeError("Scientific sources changed during run; preserve but do not use results")
        manifest["artifacts_sha256"] = {
            str(path.relative_to(destination)): sha256(path)
            for path in sorted(destination.rglob("*")) if path.is_file() and path != destination / "manifest.json"
        }
        manifest["status"] = "complete"
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error"] = repr(exc)
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - started
        manifest["max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        manifest["completed_analyses"] = len(results)
        write_json(destination / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pilot-manifest")
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--shard-count", type=int)
    args = parser.parse_args()
    run(args.config, args.output, args.pilot_manifest, args.shard_index, args.shard_count)

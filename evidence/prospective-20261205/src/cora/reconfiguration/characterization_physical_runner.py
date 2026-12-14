"""Future physical characterization runner; the held protocol cannot execute.

This module submits no jobs. A controller must provide a reviewed NEW protocol,
the frozen preparation, fresh quota evidence and an existing OAR reservation in
the shared ledger. Native imports occur only in child recorder processes after
these checks. The selectors receive observed means, never the reference bank.

Allocation/quota receipt formats are intentionally distinct from historical
server campaigns. All eight allocated cores, including installation and export,
are charged from scheduler start. Unknown allocations retain their reservation.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import importlib.metadata
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import uuid

from cora.server.storage import atomic_json, digest, identity, lock, now, safe_relative

FORMAT = "cora-characterization-physical-run-v1"
EXPORT_FORMAT = "cora-characterization-physical-export-v1"
REVISION = "icaps-characterization-2026-11-28"
METHODS = ("best_observed", "affine_optimal_box", "conditioned_set")
APPROVED_SOURCE_PATHS = (
    "src/cora/reconfiguration/characterization_physical_runner.py",
    "src/cora/reconfiguration/characterization_protocol.py",
    "scripts/run_icaps_characterization_physical.py",
    "scripts/generate_icaps_conditioned_values.py",
    "src/cora/constrained/features.py",
    "src/cora/constrained/constraints.py",
    "src/cora/constrained/native.py",
    "src/cora/reconfiguration/box_reconstruction.py",
    "src/cora/reconfiguration/identified_set.py",
    "src/cora/organization.py",
    "src/cora/benchmarks/native_env.py",
    "src/cora/benchmarks/native_shared.py",
    "third_party/JaxMARL/jaxmarl/environments/jaxnav/jaxnav_env.py",
    "third_party/JaxMARL/jaxmarl/environments/jaxnav/maps/grid_map.py",
    "third_party/JaxMARL/jaxmarl/environments/jaxnav/maps/map.py",
)


def _read(path):
    return json.loads(Path(path).read_text())


def _utc(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("UTC-aware timestamps required")
    return result.astimezone(timezone.utc)


def scientific_authorization(root, config):
    """HOLD is checked before numerical helpers, backend factories or writes."""
    root = Path(root)
    cfg = _read(config)
    review = _read(root / safe_relative(cfg["priority_review"]))
    if review.get("physical_status") != "pass":
        raise ValueError("HOLD_PHYSICAL: " + review.get("reason", "Scientific priority has not passed"))
    # This helper imports no native environment. The early branch above remains
    # executable even when numerical helpers are prohibited by an import guard.
    from cora.reconfiguration.characterization_protocol import scientific_gate
    scientific_gate(review, cfg)
    evidence = review["review_evidence"]
    for label in ("priority", "theory"):
        relative = evidence.get(label + "_note")
        if not relative or digest(root / safe_relative(relative)) != evidence.get(label + "_sha256"):
            raise ValueError("Scientific evidence is missing or altered: " + label)
    if cfg.get("study") == "icaps-characterization-physical-v1":
        raise ValueError("HOLD_PHYSICAL: use a reviewed new study version and new seeds")
    approved = review.get("approved_source_hashes", {})
    if not set(APPROVED_SOURCE_PATHS) <= set(approved):
        raise ValueError("Scientific review must bind every required scientific source")
    for relative, sha in approved.items():
        if digest(root / safe_relative(relative)) != sha:
            raise ValueError("Executed source differs from scientific review: " + relative)
    return cfg, review


def _quota(receipt, cfg, *, at, submission=False):
    if receipt.get("format") != "cora-characterization-quota-v1":
        raise ValueError("Unsupported quota receipt")
    if receipt.get("protocol_sha256") != identity(cfg):
        raise ValueError("Quota receipt covers another protocol")
    age = (at - _utc(receipt["checked_utc"])).total_seconds()
    if age < 0 or age > 300:
        raise ValueError("Quota evidence must precede submission/runtime by at most 300 seconds")
    for name in ("required_bytes", "required_inodes"):
        if type(receipt.get(name)) is not int or receipt[name] <= 0:
            raise ValueError("Positive bytes AND inode projection required")
    if not receipt.get("projection_basis"):
        raise ValueError("Quota projection needs a documented basis")
    if receipt.get("report", {}).get("quota_exact", {}).get("code") != 0:
        raise ValueError("The raw byte/inode quota command did not succeed")
    from cora.server.grid5000 import quota_capacity
    capacity = quota_capacity(receipt["report"])
    if any(capacity[available] < receipt[needed] for available, needed in (
            ("available_bytes", "required_bytes"), ("available_inodes", "required_inodes"))):
        raise ValueError("Projected raw records plus export exceed quota; no trace deletion or protocol reduction")
    return {**capacity, "submission_check": submission,
            "required_bytes": receipt["required_bytes"], "required_inodes": receipt["required_inodes"]}


def _ledger_check(ledger, allocation, cfg):
    if ledger.get("version") != 1 or ledger.get("total_cap") != 512:
        raise ValueError("The complete shared 512 core-hour ledger is required")
    if ledger.get("caps") != {"development": 64., "pilot": 64., "final": 384.}:
        raise ValueError("Historical stage caps changed")
    entries = ledger.get("allocations", {})
    provision = entries.get(REVISION + "-local-provision", {})
    if (provision.get("stage"), provision.get("cores"), provision.get("reserved_core_hours"),
            provision.get("metadata", {}).get("characterization_local_provision_id")) != (
            "development", 1, cfg["resources"]["controlled_and_local_core_hour_reserve"], REVISION):
        raise ValueError("The shared ledger must include the eight-hour local planning provision")
    if "characterization_revision_id" in provision.get("metadata", {}):
        raise ValueError("Local provision must not also be charged as a physical revision allocation")
    identifier = allocation["allocation_id"]
    if identifier not in entries:
        raise ValueError("Allocation was not reserved before execution")
    entry = entries[identifier]
    expected = 8 * allocation["requested_wall_seconds"] / 3600
    if (entry.get("cores"), entry.get("stage"), entry.get("reserved_core_hours")) != (
            8, allocation["stage"], expected):
        raise ValueError("Allocation and shared ledger disagree")
    if entry.get("metadata", {}).get("characterization_revision_id") != REVISION:
        raise ValueError("Allocation lacks the shared characterization revision identifier")
    def charged(value):
        # Only a settled scheduler outcome releases reserved capacity. Partial
        # progress facts or an unknown outcome cannot free the remaining lease.
        reserved = value.get("reserved_core_hours")
        actual = value.get("actual_core_hours", reserved)
        if any(type(hours) not in (int, float) or not math.isfinite(hours) or hours < 0
               for hours in (reserved, actual)):
            raise ValueError("Malformed historical allocation charge")
        hours = actual if value.get("state") == "completed" else max(reserved, actual)
        if not isinstance(hours, (int, float)) or not math.isfinite(hours) or hours < 0:
            raise ValueError("Malformed historical allocation charge")
        return hours
    historical = sum(charged(e) for e in entries.values())
    if any(sum(charged(e) for e in entries.values() if e.get("stage") == stage) > cap + 1e-10
           for stage, cap in ledger["caps"].items()):
        raise ValueError("Historical stage core-hour ceiling exceeded")
    reserve = cfg["resources"]["controlled_and_local_core_hour_reserve"]
    revised = reserve + sum(charged(e) for e in entries.values()
        if e.get("metadata", {}).get("characterization_revision_id") == REVISION)
    if historical > 512 + 1e-10 or revised > 64 + 1e-10:
        raise ValueError("512 historical or 64 revision core-hour ceiling exceeded")
    if entry.get("state") == "completed":
        raise ValueError("A completed allocation cannot start new physical work")
    return {"historical_core_hours": historical, "revision_core_hours": revised,
            "local_reserve_core_hours": reserve}


def preflight(root, cfg, preparation, allocation, quota, ledger, stage):
    """Validate immutable inputs and resource evidence; no native imports."""
    root = Path(root)
    for name, path in (("preparation", preparation), ("allocation", allocation),
                       ("quota", quota), ("ledger", ledger)):
        if path is None:
            raise ValueError("Missing required " + name + " receipt after scientific authorization")
    prep = Path(preparation)
    prepared = _read(prep / "prepared_protocol.json")
    if prepared.get("format") != "cora-characterization-preparation-v1" or prepared.get("protocol") != cfg:
        raise ValueError("Preparation does not cover this reviewed protocol")
    if prepared.get("fingerprint") != identity({key: value for key, value in prepared.items()
                                              if key not in ("fingerprint", "prepared_utc")}):
        raise ValueError("Prepared fingerprint does not cover its complete immutable definition")
    for relative, sha in prepared["source_hashes"].items():
        rel = safe_relative(relative)
        if digest(root / rel) != sha or digest(prep / "sources" / rel) != sha:
            raise ValueError("Prepared source missing or altered: " + relative)
    review = _read(root / cfg["priority_review"])
    if prepared.get("physical_status") != "pass" or prepared.get("scientific_gate") != review:
        raise ValueError("The frozen preparation does not contain the passed scientific review")
    for relative, sha in review["approved_source_hashes"].items():
        if prepared["source_hashes"].get(relative) != sha:
            raise ValueError("Approved source is missing from frozen preparation: " + relative)
    calibration = root / safe_relative(cfg["bound_calibration_source"])
    if digest(calibration) != cfg["bound_calibration_sha256"]:
        raise ValueError("Frozen calibration receipt changed; never recalibrate from final outcomes")
    a, q, history = _read(allocation), _read(quota), _read(ledger)
    if a.get("format") != "cora-characterization-allocation-v1" or a.get("protocol_sha256") != identity(cfg):
        raise ValueError("Unsupported allocation or different scientific protocol")
    if (stage not in ("pilot", "final") or a.get("stage") != stage or
            a.get("revision_id") != REVISION):
        raise ValueError("Allocation stage/revision mismatch")
    resources = cfg["resources"]
    expected_seconds = resources["pilot_wall_seconds" if stage == "pilot" else "main_wall_seconds"]
    if (a.get("cores"), a.get("workers"), a.get("backend"), a.get("gpu"),
            a.get("requested_wall_seconds")) != (8, 4, "cpu", False, expected_seconds):
        raise ValueError("Only the frozen eight-core/four-worker CPU allocation is supported")
    if (resources.get("cores"), resources.get("workers"), resources.get("gpu"),
            resources.get("revision_core_hour_cap"), resources.get("historical_core_hour_cap"),
            resources.get("controlled_and_local_core_hour_reserve")) != (8, 4, False, 64, 512, 8):
        raise ValueError("Protocol hardware or resource caps changed")
    if type(a.get("oar_job_id")) is not int or str(a["oar_job_id"]) != os.environ.get("OAR_JOB_ID"):
        raise ValueError("Execution requires the matching allocated OAR job, never a frontend")
    snapshot = a.get("ledger_snapshot")
    if not isinstance(snapshot, dict) or a.get("ledger_snapshot_identity") != identity(snapshot):
        raise ValueError("Missing or altered pre-reserved ledger snapshot")
    budget = _ledger_check(history, a, cfg)
    _ledger_check(snapshot, a, cfg)
    prior_quota = _quota(a["quota_before_submission"], cfg, at=_utc(a["submitted_utc"]), submission=True)
    current_quota = _quota(q, cfg, at=datetime.now(timezone.utc))
    start = _utc(a["started_utc"])
    if start < _utc(a["submitted_utc"]) or start > datetime.now(timezone.utc):
        raise ValueError("Invalid scheduler start time")
    remaining = expected_seconds - (datetime.now(timezone.utc)-start).total_seconds() - 120
    if remaining <= 0:
        raise ValueError("Allocation has no time left after installation/export reserve")
    # The approved interface deliberately supports exactly the prepared native
    # six-robot catalogue; no implicit conversion to another benchmark occurs.
    if (cfg.get("blocks"), cfg.get("agents"), cfg.get("horizon"), cfg.get("gamma"),
            cfg.get("contexts"), cfg.get("native_rewards_modified")) != (
            2, 6, 120, .99, ["isolated", "shared"], False):
        raise ValueError("Unsupported physical benchmark; a new adapter is required")
    if (cfg.get("access") != {"full": [], "restricted": [[0, 1], [1, 0]]}
            or cfg.get("prefixes") != {"full": [4, 8, 14, 20], "restricted": [4, 8, 14]}
            or cfg.get("methods") != list(METHODS)
            or cfg.get("observation_noise_proxy_std") != 0.):
        raise ValueError("The native access, methods, prefixes or observation model differ from the supported adapter")
    if any(cfg["seed_ranges"][name][1]-cfg["seed_ranges"][name][0]+1 != count
           for name, count in (("pilot", 1), ("final", 30))):
        raise ValueError("The physical protocol requires one pilot seed and thirty final seeds")
    return {"prepared": prepared, "allocation": a, "quota": q,
            "quota_before_submission_capacity": prior_quota, "quota_runtime_capacity": current_quota,
            "budget": budget, "remaining_seconds": remaining,
            "deadline_monotonic": time.monotonic()+remaining,
            "receipt_hashes": {name: digest(path) for name, path in (
                ("allocation", allocation), ("quota", quota), ("ledger_at_start", ledger))}}


def _source_paths(root, cfg, config):
    root = Path(root)
    paths = [Path(config).resolve(), root / "pyproject.toml",
             root / "scripts/generate_icaps_conditioned_values.py",
             root / "scripts/run_icaps_characterization_physical.py",
             root / cfg["priority_review"], root / cfg["bound_calibration_source"]]
    paths += list((root / "src/cora").rglob("*.py"))
    paths += list((root / "third_party/JaxMARL/jaxmarl").rglob("*.py"))
    return sorted(set(paths))


def _freeze(root, cfg, config, output, prepared, stage):
    root, output = Path(root), Path(output)
    paths = set(_source_paths(root, cfg, config)) | {root / rel for rel in prepared["source_hashes"]}
    sources = {str(path.relative_to(root)): digest(path) for path in sorted(paths)}
    definition = {"format": FORMAT, "protocol": cfg, "stage": stage,
                  "preparation_fingerprint": prepared["fingerprint"], "source_hashes": sources,
                  "sharding": "seed modulo four; two distinct allocated CPUs per worker",
                  "bank_order": "ascending seed within shard; isolated first for even seeds, shared first for odd seeds",
                  "native_recorder_batch": 4,
                  "numerical_environment": {"python": sys.version, "platform_machine": platform.machine(),
                      "packages": {name: importlib.metadata.version(name) for name in
                                   ("numpy", "scipy", "jax", "jaxlib", "flax")},
                      "native_jax_enable_x64": False}}
    fingerprint = identity(definition)
    path = output / "run_manifest.json"
    if path.exists():
        prior = _read(path)
        if prior["fingerprint"] != fingerprint:
            raise ValueError("Source, protocol, preparation or stage changed: use a new immutable run")
        for relative, sha in sources.items():
            if digest(output / "sources" / relative) != sha:
                raise ValueError("Archived physical runner source altered")
        return prior
    if output.exists() and any(output.iterdir()):
        raise ValueError("Refuse unrecognized nonempty physical run")
    output.mkdir(parents=True, exist_ok=True)
    for relative in sources:
        dst = output / "sources" / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / relative, dst)
    record = {**definition, "fingerprint": fingerprint, "created_utc": now()}
    atomic_json(path, record)
    return record


class NativeRecorderBackend:
    """One immutable seed bank at a time per shard; at most four in flight."""
    def __init__(self, root):
        self.root = Path(root)

    def record(self, output, cfg, seeds, stage, cpus, deadline, log_folder):
        if not seeds:
            return {"status": "empty_shard", "seeds": []}
        if not shutil.which("taskset"):
            raise ValueError("Linux taskset is required; refusing unpinned native workers")
        log_folder = Path(log_folder); log_folder.mkdir(parents=True, exist_ok=True)
        outcomes = []
        for bank in planned_banks(seeds, cfg):
            if time.monotonic() >= deadline:
                return {"status": "allocation_deadline", "banks": outcomes,
                        "pending_seeds": [s for s in seeds if s not in [o["seed"] for o in outcomes]]}
            bank_output = Path(output) / bank["directory"]
            if (bank_output / "COMPLETED.json").exists():
                _verify_files(bank_output)
                outcomes.append({"seed": bank["seed"], "status": "complete_reused", "new_episodes": 0})
                continue
            preserved = preserve_unsealed_recordings(bank_output, bank["contexts"], bank["seed"])
            outcome = self._record_bank(bank_output, cfg, bank["seed"], bank["contexts"],
                                        stage, cpus, deadline, log_folder)
            outcomes.append({"seed": bank["seed"], "preserved_unsealed_attempt": preserved, **outcome})
            if outcome["status"] != "complete":
                return {"status": outcome["status"], "banks": outcomes,
                        "pending_seeds": [s for s in seeds if s not in [o["seed"] for o in outcomes]]}
        return {"status": "complete", "banks": outcomes}

    def _record_bank(self, output, cfg, seed, contexts, stage, cpus, deadline, log_folder):
        attempt = uuid.uuid4().hex
        command = ["taskset", "-c", ",".join(map(str, cpus)), sys.executable,
                   str(self.root / "scripts/generate_icaps_conditioned_values.py"),
                   "--output", str(output), "--blocks", "2", "--scenes", *contexts,
                   "--seeds", str(seed), "--batch", "4", "--horizon", "120",
                   "--gamma", ".99", "--role", stage]
        environment = {**os.environ, "PYTHONPATH": os.pathsep.join((str(self.root / "src"),
            str(self.root / "third_party/JaxMARL"))), "JAX_PLATFORMS": "cpu",
            "CUDA_VISIBLE_DEVICES": "", "JAX_ENABLE_X64": "false", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false --xla_force_host_platform_device_count=1"}
        atomic_json(log_folder / (attempt + ".command.json"), {"command": command,
            "utc": now(), "cpus": cpus, "seeds": [seed], "contexts": contexts,
            "environment": {name: environment[name] for name in ("PYTHONPATH", "JAX_PLATFORMS",
                "CUDA_VISIBLE_DEVICES", "JAX_ENABLE_X64", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "XLA_FLAGS")}})
        started = time.monotonic()
        with (log_folder / (attempt + ".stdout")).open("a") as stdout, (log_folder / (attempt + ".stderr")).open("a") as stderr:
            process = subprocess.Popen(command, cwd=self.root, env=environment, stdout=stdout, stderr=stderr)
            try:
                code = process.wait(timeout=max(.01, deadline-time.monotonic()))
                status = "complete" if code == 0 else "recorder_failed"
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    code = process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill(); code = process.wait()
                status = "allocation_deadline"
        result = {"status": status, "returncode": code, "seeds": [seed], "contexts": contexts,
                  "elapsed_seconds": time.monotonic()-started,
                  "retained_chunks": "Only checksummed complete chunks are reused; interrupted partial files remain recorded"}
        atomic_json(log_folder / (attempt + ".result.json"), result)
        return result


def planned_banks(seeds, cfg):
    """Public deterministic scheduling; outcome values never enter the order."""
    return [{"seed": seed, "directory": f"bank_seed_{seed}",
             "contexts": list(cfg["contexts"] if seed % 2 == 0 else reversed(cfg["contexts"]))}
            for seed in sorted(seeds)]


def preserve_unsealed_recordings(bank, contexts, seed):
    """Move unsealed bytes aside before the historical recorder can retry.

    Sealed chunks stay in place and are reused. An unsealed attempt has an
    unknown execution count: it never supplies a selector observation. The
    append-only UUID folders retain all bytes even across another interruption.
    This avoids changing the historical recorder or its prior frozen studies.
    """
    bank = Path(bank)
    candidates = []
    for context in contexts:
        scene = bank / f"{context}_2" / f"seed_{seed}"
        if not scene.exists():
            continue
        if (scene / "COMPLETED.json").exists():
            _verify_files(scene)
            continue
        for chunk in sorted(scene.glob("episodes_*")):
            if (chunk / "COMPLETED.json").exists():
                _verify_files(chunk)
            elif chunk.is_dir() and any(chunk.iterdir()):
                candidates.append(chunk)
        if (scene / "static.npz").exists() and not (scene / "static_record.json").exists():
            candidates.append(scene / "static.npz")
        # A crash can occur between publishing the scalar file and sealing the
        # scene. Keep that previous file and alias before deterministic retry.
        for path in (scene / "values.json", scene.parent / f"seed_{seed}.json"):
            if path.exists():
                candidates.append(path)
    if not candidates:
        return None
    if any(path.is_symlink() for item in candidates for path in ([item] + list(item.rglob('*')) if item.is_dir() else [item])):
        raise ValueError("Unsealed recording contains a symlink")
    destination = bank / "preserved_unsealed" / uuid.uuid4().hex
    destination.mkdir(parents=True)
    files = {str(path.relative_to(bank)): digest(path) for item in candidates
             for path in (sorted(item.rglob('*')) if item.is_dir() else [item]) if path.is_file()}
    record = {"format": "cora-unsealed-attempt-v1", "seed": seed, "utc": now(),
              "state": "preserving", "original_files": files,
              "planned_moves": [str(path.relative_to(bank)) for path in candidates],
              "execution_count": None, "selector_access": False,
              "interpretation": "Unknown completed/partial physical work, charged by OAR allocation; not counted as an additional validated observation"}
    atomic_json(destination / "receipt.json", record)
    for path in candidates:
        target = destination / "data" / path.relative_to(bank)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(path, target)
    atomic_json(destination / "receipt.json", {**record, "state": "preserved"})
    return str(destination.relative_to(bank))


def _verify_files(folder, marker="COMPLETED.json"):
    folder = Path(folder); record = _read(folder / marker)
    for relative, sha in record["files"].items():
        path = folder / safe_relative(relative)
        if path.is_symlink() or not path.is_file() or digest(path) != sha:
            raise ValueError("Missing or altered native trace: " + str(path))
    return record


def _native_banks(output, cfg, stage):
    """Validate each immutable single-seed bank, including unfinished banks."""
    first, last = cfg["seed_ranges"][stage]
    scientific_sources = _read(Path(output) / "run_manifest.json")["source_hashes"]
    for shard in range(4):
        base = Path(output) / "reference_shards" / f"shard_{shard}"
        if not base.exists():
            continue
        plans = planned_banks([s for s in range(first, last+1) if s % 4 == shard], cfg)
        if any(p.name not in {b["directory"] for b in plans} for p in base.iterdir()):
            raise ValueError("Unexpected bank or historical shard layout in native references")
        for plan in plans:
            bank = base / plan["directory"]
            if not bank.exists():
                continue
            if bank.is_symlink():
                raise ValueError("Native bank cannot be a symlink")
            if not (bank / "manifest.json").exists():
                if any(bank.glob("**/COMPLETED.json")):
                    raise ValueError("Completed native data lack their immutable source manifest")
                continue  # interrupted snapshot is retained but cannot be reused
            native_manifest = _read(bank / "manifest.json")
            native_config = native_manifest.get("config", {})
            expected_config = {"blocks": [2], "scenes": plan["contexts"], "seeds": [plan["seed"]],
                "batch": 4, "horizon": 120, "gamma": .99, "role": stage,
                "swap_cost": .01, "controller": "current", "workers": 1, "training_steps": 0}
            if (native_manifest.get("format") != "cora-conditioned-native-v1"
                    or native_config != expected_config
                    or native_manifest.get("environment", {}).get("backend") != "cpu"
                    or native_manifest.get("environment", {}).get("jax_enable_x64") is not False):
                raise ValueError("Native recorder bank configuration/backend changed")
            native_required = set(APPROVED_SOURCE_PATHS) - {"scripts/run_icaps_characterization_physical.py"}
            if not native_required <= set(native_manifest.get("sources", {})):
                raise ValueError("Native recorder scientific source closure is incomplete")
            for relative, sha in native_manifest.get("sources", {}).items():
                if scientific_sources.get(relative) != sha or digest(bank / "sources" / safe_relative(relative)) != sha:
                    raise ValueError("Native recorder source differs from the outer frozen release")
            fingerprint = identity({"config": native_config, "sources": native_manifest.get("sources", {}),
                                    "environment": native_manifest["environment"]})
            if fingerprint != native_manifest.get("fingerprint"):
                raise ValueError("Native recorder fingerprint is inconsistent")
            if (bank / "COMPLETED.json").exists():
                if _verify_files(bank).get("fingerprint") != fingerprint:
                    raise ValueError("Sealed native bank fingerprint changed")
                if not all((bank / f"{context}_2" / f"seed_{plan['seed']}" / "COMPLETED.json").is_file()
                           for context in plan["contexts"]):
                    raise ValueError("Sealed native bank lacks one of its planned contexts")
            yield bank, plan, fingerprint


def _scene_records(output, cfg, stage):
    """Read only validated native scenes; partial episodes are never references."""
    import numpy as np
    from itertools import permutations
    from cora.reconfiguration.characterization_protocol import catalogue
    states = [list(state) for state in catalogue()]
    seen = set()
    for bank, plan, native_fingerprint in _native_banks(output, cfg, stage):
        for context in plan["contexts"]:
            folder = bank / f"{context}_2"
            for scene in sorted(folder.glob("seed_*")):
                if not scene.is_dir() or not (scene / "COMPLETED.json").exists():
                    continue
                complete = _verify_files(scene)
                row = _read(scene / "values.json")
                key = row["scene"], row["seed"]
                if (key in seen or row["seed"] != plan["seed"] or scene.name != f"seed_{plan['seed']}"
                        or row["scene"] != context or row.get("blocks") != 2 or row.get("role") != stage
                        or row["states"] != states or complete.get("episodes") != 20
                        or row.get("fingerprint") != native_fingerprint
                        or complete.get("fingerprint") != native_fingerprint):
                    raise ValueError("Native scene identity, catalogue, coverage or shard conflict")
                if not (folder / f"seed_{row['seed']}.json").is_file() or digest(folder / f"seed_{row['seed']}.json") != digest(scene / "values.json"):
                    raise ValueError("Scalar alias differs from the sealed scene")
                if len(row["values"]) != 20 or not np.isfinite(row["values"]).all():
                    raise ValueError("Twenty finite private reference values required")
                local = tuple(permutations(range(3)))
                def swaps(p):
                    return 0 if tuple(p) == (0, 1, 2) else (1 if sum(i != j for i, j in enumerate(p)) == 2 else 2)
                costs = [.01*sum(swaps(local[s]) for s in state) for state in states]
                if not np.allclose(row["costs"], costs, rtol=0, atol=1e-12):
                    raise ValueError("Known deployment costs differ from minimal commitment swaps")
                seen.add(key)
                yield scene, row


def _chunk_identity(chunk, context, seed, fingerprint):
    """Check that numeric rows, episode identities and return metadata agree."""
    import numpy as np
    record = _verify_files(chunk)
    meta = _read(Path(chunk) / "meta.json")
    organizations = meta.get("organization_indices", [])
    if (not organizations or any(type(i) is not int or not 0 <= i < 20 for i in organizations)
            or len(organizations) != len(set(organizations))):
        raise ValueError("Invalid organization indices in native chunk")
    for value in (meta, record):
        if (value.get("format"), value.get("scene"), value.get("blocks"), value.get("seed"),
                value.get("fingerprint"), value.get("organization_indices")) != (
                "cora-conditioned-native-v1", context, 2, seed, fingerprint, organizations):
            raise ValueError("Native chunk is associated with another scene, source or organization")
    expected_ids = [f"{context}_2/seed_{seed}/organization_{i:05d}/stream_0" for i in organizations]
    if meta.get("episode_ids") != expected_ids or record.get("episode_ids") != expected_ids:
        raise ValueError("Native episode identities differ from organization rows")
    fields = meta.get("fields", {})
    paths = {tuple(field["path"]): name for name, field in fields.items()}
    if len(paths) != len(fields) or not {("return",), ("next_state", "goal_reached"),
                                       ("next_state", "move_term")} <= set(paths):
        raise ValueError("Native trace fields are missing or ambiguous")
    with np.load(Path(chunk) / "trace.npz", allow_pickle=False) as saved:
        if not np.array_equal(saved["organization_indices"], organizations):
            raise ValueError("Numeric trace rows differ from organizational metadata")
        for name, field in fields.items():
            array = saved[name]
            if (array.ndim < 1 or array.shape[0] != len(organizations)
                    or list(array.shape) != field.get("shape") or str(array.dtype) != field.get("dtype")
                    or array.dtype.kind not in "biufc"):
                raise ValueError("Native state, observation, action or return array schema changed")
        returns = saved[paths[("return",)]]
        if (returns.shape != (len(organizations),) or not np.isfinite(returns).all()
                or not np.array_equal(returns, meta.get("returns"))
                or meta.get("returns") != record.get("returns")):
            raise ValueError("Native return observations differ from numeric episode rows")
    return organizations


def _coverage(output, cfg, stage, completed):
    """Report every planned world and all validated episodes, also before a scene seals."""
    first, last = cfg["seed_ranges"][stage]
    sealed = set(completed)
    worlds = {seed: {context: {"status": "not_started", "validated_episodes": 0}
                     for context in cfg["contexts"]} for seed in range(first, last+1)}
    preserved_attempts = []
    for bank, plan, fingerprint in _native_banks(output, cfg, stage):
        for attempt in sorted((bank / "preserved_unsealed").glob("*")):
            preserved_attempts.append({"path": str(attempt.relative_to(output)),
                "execution_count": None, "selector_access": False,
                "preserved_files": sum(p.is_file() for p in attempt.rglob('*'))})
        for context in plan["contexts"]:
            scene = bank / f"{context}_2" / f"seed_{plan['seed']}"
            if not scene.exists():
                continue
            indices = set(); unsealed = []
            for chunk in sorted(scene.glob("episodes_*")):
                if not chunk.is_dir():
                    continue
                if not (chunk / "COMPLETED.json").exists():
                    unsealed.append(str(chunk.relative_to(output))); continue
                organizations = _chunk_identity(chunk, context, plan["seed"], fingerprint)
                if indices.intersection(organizations):
                    raise ValueError("Native episode duplication or invalid organization in partial coverage")
                indices.update(organizations)
            status = "complete" if f"{context}_{plan['seed']}" in sealed else "partial"
            if status == "complete" and len(indices) != 20:
                raise ValueError("Complete scene does not retain twenty distinct sealed episodes")
            worlds[plan["seed"]][context] = {"status": status, "validated_episodes": len(indices),
                "validated_organization_indices": sorted(indices), "unsealed_chunk_paths": unsealed}
    context_counts = {context: sum(w[context]["status"] == "complete" for w in worlds.values())
                      for context in cfg["contexts"]}
    paired = [seed for seed, w in worlds.items() if all(s["status"] == "complete" for s in w.values())]
    episodes = sum(s["validated_episodes"] for w in worlds.values() for s in w.values())
    return {"completed_scenes": len(completed), "expected_scenes": len(worlds)*2,
        "complete": len(completed) == len(worlds)*2, "scene_ids": completed,
        "completed_by_context": context_counts, "paired_complete_seeds": paired,
        "unpaired_or_pending_seeds": [seed for seed in worlds if seed not in paired],
        "worlds": {str(seed): world for seed, world in worlds.items()},
        "physical_episodes": episodes, "complete_scene_episodes": len(completed)*20,
        "preserved_unsealed_attempts": preserved_attempts,
        "episode_count_status": "Exact for sealed episode chunks; unsealed chunks are retained with unknown execution count",
        "schedule": {"workers": 4, "maximum_inflight_worlds": 4,
            "seed_order": "ascending within seed-modulo-four shard",
            "context_order": "isolated/shared for even seeds; shared/isolated for odd seeds"}}


def _episode_metrics(scene, organization):
    import numpy as np
    for chunk in sorted(Path(scene).glob("episodes_*")):
        if not (chunk / "COMPLETED.json").exists():
            continue
        _verify_files(chunk)
        meta = _read(chunk / "meta.json")
        if organization not in meta["organization_indices"]:
            continue
        local = meta["organization_indices"].index(organization)
        with np.load(chunk / "trace.npz", allow_pickle=False) as saved:
            keys = {tuple(field["path"]): name for name, field in meta["fields"].items()}
            reached = saved[keys[("next_state", "goal_reached")]][local]
            collisions = saved[keys[("next_state", "move_term")]][local]
            value = float(saved[keys[("return",)]][local])
        return {"goals": int(np.any(reached, axis=0).sum()),
                "collisions": int(np.any(collisions, axis=0).sum()),
                "episode_id": meta["episode_ids"][local], "recorded_return": value,
                "trace_file": str((chunk / "trace.npz").relative_to(scene)),
                "trace_sha256": digest(chunk / "trace.npz")}
    raise ValueError("Missing selected organization's recorded trajectory")


def analyse(output):
    """Rebuild all decisions/statistics solely from completed recorded scenes."""
    import numpy as np
    from cora.reconfiguration.characterization_protocol import ordered_pool, compare_observations, evaluate_intervals
    output = Path(output); manifest = _read(output / "run_manifest.json")
    if manifest.get("format") != FORMAT:
        raise ValueError("Unsupported physical run format")
    for relative, sha in manifest["source_hashes"].items():
        if digest(output / "sources" / relative) != sha:
            raise ValueError("Frozen source altered before reconstruction")
    cfg, stage = manifest["protocol"], manifest["stage"]
    decisions = output / "analysis" / "units"; completed = []
    groups = {}
    for scene, row in _scene_records(output, cfg, stage):
        name = f"{row['scene']}_{row['seed']}"
        target = decisions / name
        definition = {"scene_sha256": digest(scene / "COMPLETED.json"),
                      "fingerprint": manifest["fingerprint"]}
        existing = target / "COMPLETED.json"
        if existing.exists():
            record = _verify_files(target)
            if record.get("inputs") != definition:
                raise ValueError("Analysis checkpoint conflicts with recorded scene")
            result = _read(target / "result.json")
        else:
            truth = np.asarray(row["values"]); costs = np.asarray(row["costs"])
            records = []
            for access, withheld in cfg["access"].items():
                features, order = ordered_pool(row["states"], withheld)
                for count in cfg["prefixes"][access]:
                    pool = np.asarray(order[:count], int)
                    # Only the measured prefix crosses the selector interface.
                    chosen = compare_observations(features, pool, truth[pool].copy(), costs,
                                                   cfg["structural_bounds"][row["scene"]])
                    methods = {}
                    for method, proposal in chosen.items():
                        metrics = evaluate_intervals(proposal, truth, costs, pool)
                        physical = _episode_metrics(scene, metrics["suggested_index"])
                        if abs(physical["recorded_return"]-truth[metrics["suggested_index"]]) > 1e-6:
                            raise ValueError("Selected trace and scalar private reference disagree")
                        methods[method] = {**metrics, "physical": physical}
                    records.append({"access": access, "prefix": count, "pool": pool.tolist(),
                                    "observations": truth[pool].tolist(),
                                    "known_costs": costs.tolist(),
                                    "eta": cfg["structural_bounds"][row["scene"]],
                                    "bound_status": "assumed; no certified physical adoption",
                                    "logical_queries_per_method": count, "shared_physical_references": True,
                                    "methods": methods})
            result = {"context": row["scene"], "seed": row["seed"], "records": records,
                      "reference_only": True, "reference_values": row["values"],
                      "reference_scene": str(scene.relative_to(output)),
                      "reference_episodes": 20, "new_episodes_during_analysis": 0}
            target.mkdir(parents=True, exist_ok=True)
            atomic_json(target / "result.json", result)
            atomic_json(existing, {"format": FORMAT, "inputs": definition,
                                  "files": {"result.json": digest(target / "result.json")}})
        completed.append(name)
        for record in result["records"]:
            key = f"{result['context']}/{record['access']}/prefix_{record['prefix']}"
            groups.setdefault(key, []).append((result["seed"], record))
    summary = {"format": FORMAT, "fingerprint": manifest["fingerprint"],
               "coverage": _coverage(output, cfg, stage, completed),
               "new_physical_episodes_in_analysis": 0,
               "inclusion": "All validated scenes, including unfavorable or inconsistent models",
               "interpretation": "Hypothesis-dependent proposals; no certified adoption. Unknown targets remain in denominators.",
               "groups": {}}
    rng = np.random.default_rng(cfg["uncertainty"]["bootstrap_seed"])
    for key, entries in groups.items():
        first = entries[0][1]
        group = {"independent_scenes": len(entries), "methods": {},
                 "seeds": [seed for seed, _ in entries], "primary": first["prefix"] == cfg["primary_prefix"]}
        for method in METHODS:
            rows = [r["methods"][method] for _, r in entries]
            aggregate = {}
            for metric in ("proposal_regret", "proposal_harmful", "proposal_abstained", "proposal_untested",
                           "finite_target_count", "total_target_count", "algebraic_identifiable_target_fraction",
                           "covered_and_finite_fraction", "all_finite_intervals_cover", "mean_finite_untested_width"):
                values = [r[metric] for r in rows if r.get(metric) is not None]
                aggregate[metric] = float(np.mean(values)) if values else None
                aggregate[metric+"_available_scenes"] = len(values)
            aggregate["statuses"] = {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})}
            for metric in ("goals", "collisions"):
                aggregate[metric] = float(np.mean([r["physical"][metric] for r in rows]))
            group["methods"][method] = aggregate
        for metric in ("proposal_regret", "mean_finite_untested_width"):
            paired = [r["methods"]["conditioned_set"][metric]-r["methods"]["affine_optimal_box"][metric]
                      for _, r in entries if r["methods"]["conditioned_set"].get(metric) is not None
                      and r["methods"]["affine_optimal_box"].get(metric) is not None]
            contrast = {"paired_scenes": len(paired), "total_scenes": len(entries)}
            if paired:
                values = np.asarray(paired); n = len(values)
                boot = values[rng.integers(0, n, (cfg["uncertainty"]["bootstrap_resamples"], n))].mean(axis=1)
                tail = cfg["uncertainty"]["family_alpha"]/(2*cfg["uncertainty"]["family_size"])
                contrast.update(mean=float(values.mean()), ci95=np.quantile(boot, [.025, .975]).tolist(),
                    family_adjusted_interval=np.quantile(boot, [tail, 1-tail]).tolist() if group["primary"] else None)
            group["conditioned_minus_affine_"+metric] = contrast
        summary["groups"][key] = group
    atomic_json(output / "analysis" / "summary.json", summary)
    return summary


def execute(root, config_path, preparation, output, allocation_receipt, quota_receipt,
            ledger, stage, *, backend_factory=None):
    """Run only after the non-overridable scientific and resource preflight."""
    root, output = Path(root).resolve(), Path(output).resolve()
    cfg, review = scientific_authorization(root, config_path)
    checks = preflight(root, cfg, preparation, allocation_receipt, quota_receipt, ledger, stage)
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 8:
        raise ValueError("Eight allocated CPUs are required; no silent resource replacement")
    manifest = _freeze(root, cfg, config_path, output, checks["prepared"], stage)
    if backend_factory is None:
        backend_factory = NativeRecorderBackend
    backend = backend_factory(root)
    session = output / "sessions" / (uuid.uuid4().hex + ".json")
    record = {"format": FORMAT, "utc": now(), "state": "running", "stage": stage,
              "fingerprint": manifest["fingerprint"], "scientific_review": review,
              "allocation": checks["allocation"], "quota": checks["quota"],
              "budget_at_start": checks["budget"], "receipt_hashes": checks["receipt_hashes"],
              "actual_affinity": cpus, "worker_cpus": [cpus[i*2:(i+1)*2] for i in range(4)],
              "python": sys.version, "platform": platform.platform(), "command": sys.argv,
              "scheduler_environment": {k: v for k, v in os.environ.items() if k.startswith("OAR_")}}
    started = time.monotonic(); atomic_json(session, record)
    low, high = cfg["seed_ranges"][stage]
    def worker(index):
        seeds = [seed for seed in range(low, high+1) if seed % 4 == index]
        return backend.record(output / "reference_shards" / f"shard_{index}", cfg, seeds,
            stage, cpus[index*2:(index+1)*2], checks["deadline_monotonic"], output / "logs" / f"shard_{index}")
    with lock(output / "physical-run.lock"):
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                outcomes = list(pool.map(worker, range(4)))
            record.update(state="recorders_finished", outcomes=outcomes,
                          elapsed_seconds=time.monotonic()-started)
            atomic_json(session, record)
            # Recheck the shared ledger before the next allocation can rely on
            # coverage. Scheduler settlement remains the OAR controller's job.
            _ledger_check(_read(ledger), checks["allocation"], cfg)
            summary = analyse(output)
            record.update(state="complete" if summary["coverage"]["complete"] else "partial",
                          coverage=summary["coverage"], elapsed_seconds=time.monotonic()-started)
            atomic_json(session, record)
            atomic_json(output / "COMPLETED.json", {"format": FORMAT, "coverage": summary["coverage"],
                "files": {str(p.relative_to(output)): digest(p) for p in sorted(output.rglob("*"))
                          if p.is_file() and p != output / "COMPLETED.json" and
                          "export" not in p.relative_to(output).parts and not p.name.endswith(".lock")}})
            return summary
        except BaseException as error:
            atomic_json(session, {**record, "state": "interrupted", "error": repr(error),
                                  "elapsed_seconds": time.monotonic()-started,
                                  "validated_chunks_retained": True})
            raise


def export_campaign(output):
    """Portable exhaustive snapshot with a dedicated versioned format."""
    output = Path(output).resolve(); manifest = _read(output / "run_manifest.json")
    if manifest.get("format") != FORMAT:
        raise ValueError("Unsupported physical campaign")
    destination = output / "export"; payload = destination / "payload"
    payload.mkdir(parents=True, exist_ok=True)
    files = {}
    with lock(output / "physical-export.lock"):
        for directory, dirs, names in os.walk(output):
            current = Path(directory)
            if current == output:
                dirs[:] = [name for name in dirs if name != "export"]
            for name in names:
                src = current / name
                if src.is_symlink():
                    raise ValueError("Symlink cannot be exported")
                if src.name.endswith(".lock"):
                    continue  # Empty runtime mutexes contain no observations.
                relative = src.relative_to(output); dst = payload / relative
                dst.parent.mkdir(parents=True, exist_ok=True)
                temporary = dst.with_name(dst.name + ".copying")
                shutil.copyfile(src, temporary); os.replace(temporary, dst)
                files[str(relative)] = {"sha256": digest(dst), "bytes": dst.stat().st_size}
        atomic_json(destination / "bundle.json", {"format": EXPORT_FORMAT, "schema_version": 1,
            "run_fingerprint": manifest["fingerprint"], "stage": manifest["stage"],
            "files": files, "exported_utc": now(),
            "partial_traces": "All unique partial files and logs retained; only sealed scenes enter analysis"})
    return destination


def import_campaign(bundle, destination):
    """Verify all bytes before import; identical repeats do not duplicate files."""
    bundle, destination = Path(bundle), Path(destination)
    record = _read(bundle / "bundle.json")
    if record.get("format") != EXPORT_FORMAT or record.get("schema_version") != 1:
        raise ValueError("Unsupported physical export format")
    payload = bundle / "payload"
    actual = {str(p.relative_to(payload)) for p in payload.rglob("*") if p.is_file()}
    if actual != set(record["files"]):
        raise ValueError("Missing or extra exported physical file")
    conflicts = []
    for relative, expected in record["files"].items():
        rel = safe_relative(relative); src, dst = payload / rel, destination / rel
        if src.is_symlink() or src.stat().st_size != expected["bytes"] or digest(src) != expected["sha256"]:
            raise ValueError("Altered physical export: " + relative)
        if dst.exists() and (dst.is_symlink() or digest(dst) != expected["sha256"]):
            conflicts.append(relative)
    # Changed snapshots are imported under a new destination. This conservative
    # first format refuses conflicts instead of overwriting provenance or data.
    if conflicts:
        raise ValueError("Physical import conflict; use another snapshot destination: " + ", ".join(conflicts[:10]))
    manifest = _read(payload / "run_manifest.json")
    if manifest.get("fingerprint") != record["run_fingerprint"]:
        raise ValueError("Export fingerprint mismatch")
    copied = identical = 0
    for relative in record["files"]:
        src, dst = payload / relative, destination / relative
        if dst.exists():
            identical += 1; continue
        dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst); copied += 1
    return {"format": EXPORT_FORMAT, "copied_files": copied, "identical_files": identical,
            "server_provenance_modified": False, "new_simulated_episodes": 0}

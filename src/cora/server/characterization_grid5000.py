"""Dedicated, gated OAR transport for the physical characterization protocol.

This controller deliberately does not reuse the legacy campaign export format.
An uncertain submission retains its allocation and is never retried blindly.
No scientific gate override is exposed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import io
import json
import math
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time
import uuid

from cora.server.characterization_accounting import (
    REVISION, budget, charged as _charged, reserve_revision,
)
from cora.server.grid5000 import (
    Remote, checked_config as base_config, doctor, legacy_allocations, oar_state,
    quota_capacity,
)
from cora.server.storage import (
    ROOT, atomic_json, command, digest, identity, lock, now, read_json, run_id,
    safe_relative,
)

FORMAT = "cora-characterization-oar-v1"
EXTRA_SOURCES = (
    "scripts/run_icaps_characterization_physical.py",
    "scripts/run_grid5000_characterization.py",
    "scripts/grid5000_characterization_job.sh",
    "scripts/grid5000_characterization_bootstrap.py",
    "src/cora/server/characterization_grid5000.py",
    "src/cora/server/characterization_accounting.py",
    "src/cora/constrained/budget.py",
    "src/cora/server/storage.py",
    "pyproject.toml", "requirements-lock.txt",
    "third_party/JaxMARL/pyproject.toml",
    "third_party/JaxMARL/README.md", "third_party/JaxMARL/LICENSE",
    "third_party/grid5000/quota_4.09-1+b1_amd64.deb",
    "third_party/grid5000/quota_provenance.json",
)


def checked_config(value):
    c = base_config(value)
    if (c.get("scientific_protocol"), c["cores"], c["workers"],
            c.get("backend"), c.get("gpu")) != (
            "characterization-physical-v1", 8, 4, "cpu", False):
        raise ValueError("Only the identified eight-core/four-worker CPU characterization transport is supported")
    durations = (c["pilot_walltime"], c["main_walltime"])
    expected = (("01:00:00", "01:00:00")
                if c.get("resource_protocol") == "pilot-informed-one-hour-v1"
                else ("01:00:00", "06:00:00"))
    if c.get("resource_protocol") not in (None, "pilot-informed-one-hour-v1") or durations != expected:
        raise ValueError("Changing hardware or walltime requires a new resource protocol")
    for key in ("protocol_config", "preparation"):
        safe_relative(c[key])
    if not c.get("pilot_required_bytes", 0) > 0 or not c.get("pilot_required_inodes", 0) > 0:
        raise ValueError("Explicit pilot disk and inode projections required")
    return c


def _gate(root, config):
    # Package initialization of historical reconfiguration modules imports
    # numpy/scipy. Refuse HOLD in stdlib before reaching that package at all.
    cfg = read_json(Path(root) / config["protocol_config"])
    review = read_json(Path(root) / safe_relative(cfg["priority_review"]))
    if review.get("physical_status") != "pass":
        raise ValueError("HOLD_PHYSICAL: " + review.get("reason", "Scientific priority has not passed"))
    from cora.reconfiguration.characterization_physical_runner import scientific_authorization
    return scientific_authorization(root, Path(root) / config["protocol_config"])


def prepare_execution(root, config, output):
    """Expand the held preparation's source closure, without authorizing physics."""
    from cora.reconfiguration.characterization_protocol import prepare
    from cora.reconfiguration.characterization_physical_runner import APPROVED_SOURCE_PATHS
    root, config, output = Path(root).resolve(), Path(config).resolve(), Path(output).resolve()
    with tempfile.TemporaryDirectory(prefix="cora-characterization-prepare-") as temporary:
        staged = Path(temporary) / "preparation"
        record = prepare(root, config, staged)
        approved = record.get("scientific_gate", {}).get("approved_source_hashes", {})
        paths = set(EXTRA_SOURCES) | set(APPROVED_SOURCE_PATHS) | set(approved)
        for name in paths:
            src = root / safe_relative(name)
            if src.is_symlink() or not src.is_file():
                raise ValueError("Missing regular execution source: " + name)
            if name in approved and digest(src) != approved[name]:
                raise ValueError("Approved source changed before preparation: " + name)
            dst = staged / "sources" / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            record["source_hashes"][name] = digest(src)
        definition = {k: v for k, v in record.items() if k not in ("fingerprint", "prepared_utc")}
        record = {**definition, "fingerprint": identity(definition), "prepared_utc": now()}
        atomic_json(staged / "prepared_protocol.json", record)
        if output.exists():
            previous = read_json(output / "prepared_protocol.json")
            if previous["fingerprint"] != record["fingerprint"]:
                raise ValueError("Preparation changed: choose a new immutable output")
            for name, sha in previous["source_hashes"].items():
                if digest(output / "sources" / name) != sha:
                    raise ValueError("Existing prepared source altered")
            return previous
        output.parent.mkdir(parents=True, exist_ok=True)
        # Copy into a sibling to make the final publication atomic on one FS.
        sibling = output.with_name(output.name + ".staging-" + uuid.uuid4().hex)
        shutil.copytree(staged, sibling)
        sibling.replace(output)
    return record


def verify_preparation(root, c, cfg):
    root = Path(root)
    prepared = read_json(root / c["preparation"] / "prepared_protocol.json")
    definition = {k: v for k, v in prepared.items() if k not in ("fingerprint", "prepared_utc")}
    if prepared.get("fingerprint") != identity(definition) or prepared.get("protocol") != cfg:
        raise ValueError("Preparation identity/protocol mismatch")
    for name, sha in prepared["source_hashes"].items():
        rel = safe_relative(name)
        if digest(root / rel) != sha or digest(root / c["preparation"] / "sources" / rel) != sha:
            raise ValueError("Executed source changed after preparation: " + name)
    if not set(EXTRA_SOURCES) <= set(prepared["source_hashes"]):
        raise ValueError("Preparation lacks the dedicated OAR execution sources")
    return prepared


def build_release(root, c, folder):
    """Capture native sources as installed locally; never clone a moving remote."""
    root, folder = Path(root).resolve(), Path(folder)
    cfg = read_json(root / c["protocol_config"])
    prepared = verify_preparation(root, c, cfg)
    files = set()
    for base in ("src", "scripts", "configs", "docs"):
        files.update(p for p in (root / base).rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts)
    for name in ("pyproject.toml", "requirements-lock.txt", "README.md", "AI-disclosure.md"):
        files.add(root / name)
    files.update(root / name for name in prepared["source_hashes"])
    files.update(p for p in (root / c["preparation"]).rglob("*") if p.is_file())
    files.add(root / cfg["bound_calibration_source"])
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        files.add(root / "third_party/JaxMARL" / name)
    files.update(p for p in (root / "third_party/JaxMARL/jaxmarl").rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")
    hashes = {}
    for path in sorted(files):
        if path.is_symlink() or not path.is_file():
            raise ValueError("Deployment requires regular captured sources: " + str(path))
        hashes[str(path.relative_to(root))] = digest(path)
    metadata = {"format": FORMAT, "created_utc": now(), "files": hashes,
                "protocol_sha256": identity(cfg), "preparation_fingerprint": prepared["fingerprint"],
                "git_revision": subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                    capture_output=True, text=True).stdout.strip(),
                "git_status": subprocess.run(["git", "status", "--porcelain"], cwd=root,
                    capture_output=True, text=True).stdout,
                "native_source": "Actual local source snapshot, no replacement clone or checkout"}
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / "release.tar.gz"
    if destination.exists():
        raise ValueError("Release already exists; resume the immutable controller state")
    temporary = destination.with_suffix(".writing")
    with tarfile.open(temporary, "w:gz") as archive:
        for path in sorted(files):
            archive.add(path, arcname="CORA/" + str(path.relative_to(root)), recursive=False)
        payload = json.dumps(metadata, indent=2).encode()
        entry = tarfile.TarInfo("CORA/deployment.json"); entry.size = len(payload); entry.mode = 0o644
        archive.addfile(entry, io.BytesIO(payload))
    temporary.replace(destination)
    atomic_json(folder / "release.json", {**metadata, "archive_sha256": digest(destination),
                                         "archive_bytes": destination.stat().st_size,
                                         "source_bytes": sum(p.stat().st_size for p in files),
                                         "source_files": len(files)})
    return destination


def quota_receipt(report, cfg, required_bytes, required_inodes, basis, pilot_sha=None):
    if report.get("quota_exact", {}).get("code") != 0:
        raise ValueError("Raw byte/inode quota query failed")
    capacity = quota_capacity(report)
    if (type(required_bytes) is not int or type(required_inodes) is not int
            or required_bytes <= 0 or required_inodes <= 0 or not basis):
        raise ValueError("Explicit byte/inode projection required")
    if capacity["available_bytes"] < required_bytes or capacity["available_inodes"] < required_inodes:
        raise ValueError("Raw traces plus export do not fit: no cleanup or silent protocol reduction")
    return {"format": "cora-characterization-quota-v1", "protocol_sha256": identity(cfg),
            "checked_utc": now(), "report": report, "required_bytes": required_bytes,
            "required_inodes": required_inodes, "projection_basis": basis,
            "pilot_receipt_sha256": pilot_sha}


def projection(c, cfg, stage, pilot=None):
    if stage == "pilot":
        return (c["pilot_required_bytes"], c["pilot_required_inodes"],
                "Explicit conservative pilot allowance including installation, raw trajectories, and full export", None)
    if pilot is None:
        raise ValueError("Final submission requires a completed pilot resource receipt")
    p = read_json(pilot)
    if (p.get("format"), p.get("protocol_sha256"), p.get("stage"), p.get("coverage_complete")) != (
            "cora-characterization-pilot-resources-v1", identity(cfg), "pilot", True):
        raise ValueError("Pilot receipt is incomplete or covers a different protocol")
    hours = p.get("projected_core_hours")
    if not isinstance(hours, (int, float)) or not math.isfinite(hours) or hours <= 0:
        raise ValueError("Pilot lacks a finite positive time projection")
    allocated_hours = cfg["resources"]["cores"] * cfg["resources"]["main_wall_seconds"] / 3600
    if hours > allocated_hours:
        raise ValueError("Pilot projects more than the final allocated core-hours; report feasibility without reducing protocol")
    needed = (p.get("projected_raw_plus_export_bytes"), p.get("projected_raw_plus_export_inodes"))
    if any(type(x) is not int or x <= 0 for x in needed):
        raise ValueError("Pilot lacks measured byte/inode projection")
    return (*needed, "Measured complete pilot; 30 independent final scenes per context, raw plus complete export margin", digest(pilot))


def _remote_budget(remote, state, operation, **kwargs):
    source = """import sys,json
sys.path.insert(0,sys.argv[1]+'/CORA/src')
from cora.server.characterization_accounting import dispatch
result=dispatch(sys.argv[3],sys.argv[2],json.loads(sys.argv[4]))
print(json.dumps(result))"""
    return json.loads(remote.python(source, state["release"], state["ledger"], operation, json.dumps(kwargs)))


def _upload_json(remote, value, destination):
    remote.python("import json,os,sys,uuid\np=sys.argv[1];t=p+'.writing-'+uuid.uuid4().hex\nwith open(t,'w') as f: json.dump(json.loads(sys.argv[2]),f,indent=2);f.flush();os.fsync(f.fileno())\nos.replace(t,p)",
                  destination, json.dumps(value))


def submit(remote, folder, state, cfg):
    """Exactly one attempt; intent is durable before the scheduler call."""
    folder = Path(folder)
    if state.get("submission_intent"):
        raise ValueError("Unresolved submission intent: reconcile its unique OAR name before retrying")
    c = state["config"]; stage = state["stage"]
    wall = c["pilot_walltime" if stage == "pilot" else "main_walltime"]
    seconds = cfg["resources"]["pilot_wall_seconds" if stage == "pilot" else "main_wall_seconds"]
    if seconds != sum(int(value) * scale for value, scale in zip(wall.split(":"), (3600, 60, 1))):
        raise ValueError("Transport duration differs from the captured resource protocol")
    fresh = quota_receipt(doctor(remote), cfg, *state["projection"])
    nonce = uuid.uuid4().hex[:12]
    name = "cora-char-" + stage + "-" + state["run_id"][-20:] + "-" + nonce
    intent = {"format": FORMAT, "name": name, "allocation_id": name,
              "state": "reserving", "protocol_sha256": identity(cfg), "stage": stage,
              "cores": 8, "workers": 4, "backend": "cpu", "gpu": False,
              "requested_wall_seconds": seconds, "revision_id": REVISION,
              "quota_before_submission": fresh, "submitted_utc": now()}
    state["submission_intent"] = intent; atomic_json(folder / "state.json", state)
    snapshot = _remote_budget(remote, state, "reserve", identifier=name, stage=stage,
        seconds=seconds, metadata={"run_id": state["run_id"], "oar_name": name,
        "characterization_revision_id": REVISION}, legacy=state["legacy_allocations"])
    intent.update(ledger_snapshot=snapshot, ledger_snapshot_identity=identity(snapshot), state="submitting")
    control = state["control"] + "/" + nonce
    remote.command(["mkdir", "-p", control])
    intent_path = control + "/submission.json"
    _upload_json(remote, intent, intent_path)
    argv = ["bash", state["release"] + "/CORA/scripts/grid5000_characterization_job.sh",
            state["release"], state["remote_output"], control, intent_path,
            c["preparation"], c["protocol_config"], state["ledger"]]
    args = ["oarsub", "-q", c["queue"], "-p", "cluster='" + c["cluster"] + "'", "-l",
            "host=1/core=8,walltime=" + wall, "--checkpoint", str(c["checkpoint_seconds"]),
            "-n", name, "-O", control + "/oar.stdout", "-E", control + "/oar.stderr", shlex.join(argv)]
    if stage == "final":
        args[1:1] = ["-t", "night"]
    intent.update(argv=args, control=control)
    atomic_json(folder / "state.json", state)
    result = remote.command(args)
    (folder / (nonce + "-submission.txt")).write_text(result)
    match = re.search(r"^OAR_JOB_ID=(\d+)\s*$", result, re.M)
    if not match:
        raise RuntimeError("Ambiguous OAR outcome; reservation retained, reconcile name " + name)
    job = {**intent, "state": "submitted", "job_id": int(match.group(1))}
    state["jobs"].append(job); state.pop("submission_intent")
    atomic_json(folder / "state.json", state)
    return job


def launch(root, c, identifier, stage, *, pilot=None, remote=None):
    root = Path(root).resolve(); c = checked_config(c); run_id(identifier)
    cfg, review = _gate(root, c)  # Before directory creation, SSH, upload or OAR.
    prepared = verify_preparation(root, c, cfg)
    estimate = projection(c, cfg, stage, pilot)
    if stage == "final" and read_json(pilot).get("preparation_fingerprint") != prepared["fingerprint"]:
        raise ValueError("Pilot used another frozen source preparation")
    folder = root / "outputs/grid5000_characterization" / identifier
    if folder.exists():
        raise ValueError("Controller run already exists: use status/watch/retrieve/resume")
    remote = remote or Remote(c)
    prequota = quota_receipt(doctor(remote), cfg, *estimate)
    folder.mkdir(parents=True)
    release_file = build_release(root, c, folder)
    release_info = read_json(folder / "release.json")
    if prequota["required_bytes"] < release_info["source_bytes"] + release_info["archive_bytes"]:
        raise ValueError("Projection does not even cover deployment files")
    base = c["remote_base"] + "/characterization/" + identifier
    state = {"format": FORMAT, "run_id": identifier, "stage": stage, "config": c,
             "protocol_sha256": identity(cfg), "preparation_fingerprint": prepared["fingerprint"],
             "review": review, "projection": estimate, "quota_before_upload": prequota,
             "release": base + "/release", "remote_output": base + "/campaign",
             "control": base + "/control", "ledger": c["remote_base"] + "/constrained-allocation-ledger.json",
             "jobs": [], "legacy_allocations": legacy_allocations(c), "created_utc": now(),
             "release_sha256": digest(release_file)}
    atomic_json(folder / "state.json", state)
    remote.command(["mkdir", "-p", state["release"], state["control"]])
    remote.rsync(release_file, base + "/release.tar.gz", upload=True)
    extract = """import hashlib,json,pathlib,tarfile,sys
p=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2])
if hashlib.sha256(p.read_bytes()).hexdigest()!=sys.argv[3]: raise ValueError('Release checksum mismatch')
with tarfile.open(p) as t:
 for m in t.getmembers():
  q=pathlib.PurePosixPath(m.name)
  if q.is_absolute() or '..' in q.parts or not q.parts or q.parts[0]!='CORA' or not m.isfile(): raise ValueError('Unsafe release member')
 t.extractall(out,filter='data')
meta=json.loads((out/'CORA/deployment.json').read_text())
for name,sha in meta['files'].items():
 if hashlib.sha256((out/'CORA'/name).read_bytes()).hexdigest()!=sha: raise ValueError('Extracted source mismatch: '+name)
print('verified')"""
    remote.python(extract, base + "/release.tar.gz", state["release"], state["release_sha256"])
    submit(remote, folder, state, cfg)
    return state


def reconcile(remote, folder, state):
    intent = state.get("submission_intent")
    if not intent:
        return state
    data = json.loads(remote.command(["oarstat", "-u", "-J"]))
    rows = list(data.values()) if isinstance(data, dict) else data
    matches = [row for row in rows if row.get("name") == intent["name"]]
    if len(matches) != 1:
        raise ValueError("Submission remains unresolved; no automatic replacement. Search OAR history by name " + intent["name"])
    row = matches[0]; job = int(row.get("id", row.get("job_id")))
    state["jobs"].append({**intent, "state": "reconciled", "job_id": job})
    state.pop("submission_intent"); atomic_json(Path(folder) / "state.json", state)
    return state


def status(remote, folder, state):
    folder = Path(folder)
    if state.get("submission_intent"):
        reconcile(remote, folder, state)
    result = []
    for job in state["jobs"]:
        details = oar_state(remote, job["job_id"])
        atomic_json(folder / ("oar-" + str(job["job_id"]) + ".json"), details)
        if details.get("state") in ("Terminated", "Error"):
            start = details.get("startTime", details.get("start_time"))
            stop = details.get("stopTime", details.get("stop_time"))
            if start and stop and float(stop) >= float(start):
                settlement = _remote_budget(remote, state, "finish", identifier=job["allocation_id"],
                                            elapsed_seconds=float(stop)-float(start))
                job["settlement"] = settlement
        job["last_state"] = details.get("state", "unknown")
        result.append({"job_id": job["job_id"], "state": job["last_state"]})
    atomic_json(folder / "state.json", state)
    return result


def retrieve(remote, root, folder, state):
    """Retrieve dedicated export and control logs; verify before local import."""
    root, folder = Path(root), Path(folder)
    incoming = root / "imports" / ("characterization-" + state["run_id"])
    incoming.mkdir(parents=True, exist_ok=True)
    control = folder / "remote_control"
    control.mkdir(parents=True, exist_ok=True)
    # Setup failures can precede run_manifest/export. Their unique logs still
    # have to be recovered, rather than lost behind a failed export rsync.
    remote.rsync(state["control"] + "/", str(control) + "/")
    atomic_json(folder / "control_inventory.json", {"format": FORMAT, "utc": now(),
        "files": {str(p.relative_to(control)): {"sha256": digest(p), "bytes": p.stat().st_size}
                  for p in sorted(control.rglob("*")) if p.is_file()},
        "status": "snapshot; OAR stdout may still grow if the allocation is active"})
    present = remote.python("from pathlib import Path;import sys\nprint(int((Path(sys.argv[1])/'bundle.json').is_file()))",
                            state["remote_output"] + "/export").strip()
    if present != "1":
        result = {"campaign_available": False, "control_preserved": str(control),
                  "reason": "No published campaign export yet; setup/partial logs retained"}
        atomic_json(folder / "last_import.json", {"utc": now(), "result": result})
        return result
    remote.rsync(state["remote_output"] + "/export/", str(incoming) + "/")
    from cora.reconfiguration.characterization_physical_runner import import_campaign
    sha = digest(incoming / "bundle.json")
    run_base = root / "outputs/server_runs" / state["run_id"]
    # A later partial/full export changes analyses and completion markers.
    # Import it as a new immutable snapshot; never overwrite the earlier one.
    destination = run_base / "snapshots" / sha
    result = import_campaign(incoming, destination)
    atomic_json(run_base / "LATEST.json", {"format": FORMAT, "utc": now(),
        "snapshot": "snapshots/" + sha, "bundle_sha256": sha,
        "server_run_id": state["run_id"], "imported_path": str(destination)})
    atomic_json(folder / "last_import.json", {"utc": now(), "result": result,
                                              "bundle_sha256": sha, "snapshot": str(destination)})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "doctor", "pilot", "final", "status", "watch", "retrieve", "resume"))
    p.add_argument("--config", default="configs/grid5000/characterization_rennes.json")
    p.add_argument("--run-id"); p.add_argument("--pilot-receipt")
    p.add_argument("--watch", action="store_true", help="Wait for this allocation and retrieve its traces automatically")
    p.add_argument("--prepare-output", default="outputs/icaps-characterization-physical-prepared-v5")
    a = p.parse_args(); c = checked_config(read_json(ROOT / a.config))
    if a.command == "prepare":
        result = prepare_execution(ROOT, ROOT / c["protocol_config"], ROOT / a.prepare_output)
    elif a.command == "doctor":
        report = doctor(Remote(c)); result = {"report": report, "capacity": quota_capacity(report)}
    elif a.command in ("pilot", "final"):
        if not a.run_id: p.error("--run-id required")
        result = launch(ROOT, c, a.run_id, a.command, pilot=a.pilot_receipt)
        if a.watch:
            state = result; folder = ROOT / "outputs/grid5000_characterization" / a.run_id
            remote = Remote(state["config"])
            while True:
                current = status(remote, folder, state)
                print(json.dumps(current), flush=True)
                if current and all(row["state"] in ("Terminated", "Error") for row in current):
                    result = retrieve(remote, ROOT, folder, state); break
                time.sleep(c["poll_seconds"])
    else:
        if not a.run_id: p.error("--run-id required")
        run_id(a.run_id); folder = ROOT / "outputs/grid5000_characterization" / a.run_id
        state = read_json(folder / "state.json"); remote = Remote(state["config"])
        if a.command == "retrieve":
            result = retrieve(remote, ROOT, folder, state)
        elif a.command == "resume":
            cfg, _ = _gate(ROOT, state["config"])
            verify_preparation(ROOT, state["config"], cfg)
            if state.get("protocol_sha256") != identity(cfg): raise ValueError("Protocol changed; a new run is required")
            current = status(remote, folder, state)
            if any(row["state"] not in ("Terminated", "Error") for row in current):
                raise ValueError("Existing allocation is active; no duplicate submission")
            if len(state["jobs"]) >= c["max_jobs"]: raise ValueError("Maximum identified allocations reached")
            result = submit(remote, folder, state, cfg)
        elif a.command == "status":
            result = status(remote, folder, state)
        else:
            while True:
                result = status(remote, folder, state)
                print(json.dumps(result), flush=True)
                if result and all(row["state"] in ("Terminated", "Error") for row in result):
                    result = retrieve(remote, ROOT, folder, state); break
                # CLI watcher is for an unattended terminal; no sleep occurs in agent orchestration.
                time.sleep(c["poll_seconds"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

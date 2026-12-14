"""Stdlib-only shared ledger operations for the Grid'5000 frontend.

The historical budget implementation is loaded by its file path. Importing
``cora.constrained`` would execute its numerical package initializer before the
compute node has installed the environment.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

from cora.server.storage import lock, read_json

REVISION = "icaps-characterization-2026-11-28"

_budget_path = Path(__file__).resolve().parents[1] / "constrained/budget.py"
_spec = importlib.util.spec_from_file_location("cora_characterization_budget", _budget_path)
if _spec is None or _spec.loader is None:
    raise ImportError("Captured historical budget implementation is missing")
budget = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(budget)


def charged(entry):
    """Keep an unsettled allocation reserved until scheduler settlement."""
    reserved = entry.get("reserved_core_hours")
    actual = entry.get("actual_core_hours", reserved)
    if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
           for value in (reserved, actual)):
        raise ValueError("Malformed resource charge")
    return actual if entry.get("state") == "completed" else max(reserved, actual)


def _check_historical_charge(history, stage, additional):
    entries = history.get("allocations", {})
    total = sum(charged(entry) for entry in entries.values())
    stage_total = sum(charged(entry) for entry in entries.values() if entry["stage"] == stage)
    if total + additional > 512 + 1e-10 or stage_total + additional > budget.CAPS[stage] + 1e-10:
        raise ValueError("Historical core-hour ceiling reached; unsettled entries retain their reservation")


def reserve_revision(ledger, identifier, stage, seconds, metadata, legacy=None):
    """Preserve the historical format, stage caps and revision charge semantics."""
    ledger = Path(ledger)
    with lock(ledger.with_suffix(".characterization.lock")):
        if legacy:
            budget.carryover(ledger, REVISION + "-legacy-evidence", legacy)
        history = read_json(ledger) if ledger.exists() else {"allocations": {}}
        local_id = REVISION + "-local-provision"
        if local_id not in history["allocations"]:
            _check_historical_charge(history, "development", 8)
        budget.reserve(ledger, local_id, "development", 1, 8*3600,
            {"accounting_role": "local_planning_provision", "characterization_local_provision_id": REVISION,
             "note": "8h inclusive local controlled studies and engineering; conservative provision, not measured OAR use"})
        history = read_json(ledger)
        entries = history["allocations"]
        old = entries.get(identifier)
        if old:
            if (old["stage"], old["cores"], old["reserved_core_hours"], old.get("metadata")) != (
                    stage, 8, 8*seconds/3600, metadata):
                raise ValueError("Conflicting allocation identity")
            return history
        revision = 8 + sum(charged(value) for value in entries.values()
                           if value.get("metadata", {}).get("characterization_revision_id") == REVISION)
        if revision + 8*seconds/3600 > 64 + 1e-10:
            raise ValueError("64 new core-hour ceiling reached: preserve balanced partial coverage")
        _check_historical_charge(history, stage, 8*seconds/3600)
        budget.reserve(ledger, identifier, stage, 8, seconds, metadata)
        return read_json(ledger)


def dispatch(operation, ledger, arguments):
    """The only frontend operations used by the transport controller."""
    if operation == "reserve":
        return reserve_revision(ledger, **arguments)
    if operation == "finish":
        return budget.finish(ledger, **arguments)
    if operation == "read":
        if arguments:
            raise ValueError("Reading the ledger accepts no mutation arguments")
        return read_json(ledger)
    raise ValueError("Unsupported accounting operation")

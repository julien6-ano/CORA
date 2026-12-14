"""Resource accounting for prospective comparisons of organization selectors.

Each method receives its own ledger. Historical preparation is charged explicitly;
reference/oracle data are tracked separately and never passed to a selector. The
observation wrapper enforces episode and step limits *before* an environment call.
Wall time and process CPU are measured, not enforced as hard real-time limits.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import resource
import sys
import time


METHOD_PHASES = frozenset({"training", "tuning", "calibration", "decision"})
ALL_PHASES = METHOD_PHASES | {"reference"}


class BudgetExceeded(RuntimeError):
    """The next environment call would exceed a declared method budget."""


def _count(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


@dataclass(frozen=True)
class DataBudget:
    episodes: int
    steps: int

    def __post_init__(self):
        _count(self.episodes, "episodes")
        _count(self.steps, "steps")


class ResourceLedger:
    """An append-only ledger for one method's complete preparation and decision.

    Counts must include all organization-episode pairs, not just distinct random
    seeds. A failed call is charged because it may already have used resources.
    No credit is applied for amortization; shared preparation is reported in full.
    """

    def __init__(self, budget: DataBudget, *, provenance=None):
        self.budget = budget
        self._data = {phase: {"episodes": 0, "steps": 0} for phase in ALL_PHASES}
        self._measurements = []
        self._active_measurement = False
        # These are caller attestations, not verification of the cited evidence.
        self._provenance = provenance

    def charge(self, phase: str, *, episodes: int, steps: int):
        if phase not in ALL_PHASES:
            raise ValueError(f"Unknown phase: {phase}")
        _count(episodes, "episodes")
        _count(steps, "steps")
        if phase != "reference":
            total = self.method_data()
            if (total["episodes"] + episodes > self.budget.episodes
                    or total["steps"] + steps > self.budget.steps):
                raise BudgetExceeded("The next charge exceeds the method's total data budget")
        self._data[phase]["episodes"] += episodes
        self._data[phase]["steps"] += steps

    def method_data(self):
        return {key: sum(self._data[p][key] for p in METHOD_PHASES)
                for key in ("episodes", "steps")}

    def wrap_observer(self, observe, *, phase: str, steps_per_episode: int):
        """Wrap an observer with a known upper bound on steps per call.

        The step charge is conservative when episodes terminate early. For exact
        counts, an environment adapter must instead report its actual step count.
        """
        if phase not in METHOD_PHASES:
            raise ValueError("An observer exposed to a method must use a method phase")
        if _count(steps_per_episode, "steps_per_episode") == 0:
            raise ValueError("steps_per_episode must be positive")

        def guarded(*args, **kwargs):
            self.charge(phase, episodes=1, steps=steps_per_episode)
            return observe(*args, **kwargs)
        return guarded

    @contextmanager
    def measure(self, phase: str):
        """Measure a non-overlapping in-process phase, including failures.

        CPU excludes child processes and accelerator work; Linux peak RSS is a
        process lifetime high-water mark, not a phase allocation or a delta.
        Concurrent threads in this process contribute to CPU and memory.
        """
        if phase not in ALL_PHASES:
            raise ValueError(f"Unknown phase: {phase}")
        if self._active_measurement:
            raise ValueError("Measurements cannot overlap or be nested")
        self._active_measurement = True
        start_wall, start_cpu = time.perf_counter(), time.process_time()
        outcome = {"status": "complete"}
        try:
            yield outcome
        except BaseException:
            outcome["status"] = "failed"
            raise
        finally:
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            self._measurements.append({"phase": phase, "status": outcome["status"],
                "wall_seconds": time.perf_counter() - start_wall,
                "process_cpu_seconds": time.process_time() - start_cpu,
                "process_peak_rss_bytes": int(rss * 1024 if sys.platform.startswith("linux") else rss),
                "gpu_seconds": None})
            self._active_measurement = False

    def report(self):
        """Return raw phase costs and clearly scoped in-process measurements."""
        return {"data_budget": {"episodes": self.budget.episodes, "steps": self.budget.steps},
                "method_data": self.method_data(),
                "data_by_phase": {p: dict(cost) for p, cost in self._data.items()},
                "measurements": [dict(x) for x in self._measurements],
                "provenance": self._provenance,
                "measurement_scope": "current process only; GPU and children unmeasured",
                "step_accounting": "caller supplied; wrapped observers charge a fixed upper bound"}


def validate_budget_comparison(reports):
    """Check necessary accounting and provenance conditions, failing closed.

    Caller attestations are not independent verification. Passing this check does
    not by itself establish fairness, equal runtime or equal memory. The default
    process-only instrument does not measure GPU/children and cannot pass until
    external complete accounting is explicitly attested with evidence paths.
    """
    if len(reports) < 2:
        raise ValueError("At least two method reports are required")
    ceiling = reports[0]["data_budget"]
    for report in reports:
        if report["data_budget"] != ceiling:
            raise ValueError("Method data budgets differ")
        phases = report.get("data_by_phase")
        if not isinstance(phases, dict) or set(phases) != ALL_PHASES:
            raise ValueError("All data phases must be reported")
        if phases["calibration"]["episodes"] > 0 and report.get("calibration_cost_complete") is not True:
            raise ValueError("Calibration resource cost is incomplete or unverified")
        for key in ("episodes", "steps"):
            _count(ceiling[key], key)
            _count(report["method_data"][key], key)
            for phase in ALL_PHASES:
                _count(phases[phase][key], f"{phase} {key}")
            if report["method_data"][key] != sum(phases[p][key] for p in METHOD_PHASES):
                raise ValueError("Method totals disagree with phase totals")
            if report["method_data"][key] > ceiling[key]:
                raise ValueError("A method exceeds the declared budget")
        provenance = report.get("provenance")
        if not isinstance(provenance, dict) or set(provenance) != METHOD_PHASES:
            raise ValueError("Complete provenance is required for every method phase")
        for phase in METHOD_PHASES:
            item = provenance[phase]
            if (not isinstance(item, dict) or item.get("data_complete") is not True
                    or item.get("compute_complete") is not True
                    or not isinstance(item.get("evidence"), str) or not item["evidence"].strip()
                    or not isinstance(item.get("sha256"), str)):
                raise ValueError(f"Incomplete provenance for {phase}")
            path = Path(item["evidence"])
            if not path.is_file():
                raise ValueError(f"Missing provenance evidence for {phase}")
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                raise ValueError(f"Changed provenance evidence for {phase}")
            try:
                evidence = json.loads(raw)
            except (ValueError, UnicodeDecodeError) as error:
                raise ValueError(f"Invalid provenance evidence for {phase}") from error
            if not isinstance(evidence, dict):
                raise ValueError(f"Invalid provenance evidence for {phase}")
            _count(evidence.get("episodes"), f"{phase} evidence episodes")
            _count(evidence.get("steps"), f"{phase} evidence steps")
            if (evidence.get("phase") != phase
                    or evidence.get("episodes") != phases[phase]["episodes"]
                    or evidence.get("steps") != phases[phase]["steps"]
                    or evidence.get("children_accounted") is not True
                    or evidence.get("gpu_accounted") is not True
                    or evidence.get("setup_accounted") is not True):
                raise ValueError(f"Provenance evidence disagrees for {phase}")
            for name in ("wall_seconds", "cpu_seconds", "gpu_seconds", "peak_rss_bytes"):
                value = evidence.get(name)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid {name} in provenance evidence for {phase}")
        if any(m.get("status") != "complete" for m in report.get("measurements", [])):
            raise ValueError("Failed measurements cannot support a completed comparison")
    return True

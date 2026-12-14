"""No-simulation checks for the derived BRASIER cohort archive."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import types

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("verify_brasier_external_replay", ROOT / "scripts" / "verify_brasier_external_replay.py")
VERIFY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VERIFY)


def test_original_archive_preflight():
    result = VERIFY.verify_archive(VERIFY.DEFAULT_ARCHIVE)
    assert result == {"status": "ok", "source_files": 245,
                      "territories": {"forecast_day": 40, "open_season": 40},
                      "simulations_run": 0}


@pytest.mark.parametrize("target,expected", [
    ("src/cora/reconfiguration/prospective.py", "Scientific source mismatch"),
    ("third_party/brasier/README.md", "BRASIER provenance mismatch"),
    ("scripts/run_brasier_external_cohort.py", "Scientific source mismatch"),
])
def test_preflight_rejects_modified_source(tmp_path, target, expected):
    archive = tmp_path / "archive"
    shutil.copytree(VERIFY.DEFAULT_ARCHIVE, archive)
    path = archive / target
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match=expected):
        VERIFY.verify_archive(archive)


def test_preflight_rejects_changed_design(tmp_path):
    archive = tmp_path / "archive"
    shutil.copytree(VERIFY.DEFAULT_ARCHIVE, archive)
    path = archive / "configs" / "brasier_external_cohort_v1_seal.json"
    data = json.loads(path.read_text())
    data["design"]["reference_bank_per_arm"] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="scientific protocol differs"):
        VERIFY.verify_archive(archive)


def load_worker_with_stub_simulator(monkeypatch):
    """Use synthetic arrays and fake interfaces; no JAX or simulator executes."""
    jax = types.ModuleType("jax")
    jax.random = types.SimpleNamespace(PRNGKey=lambda x: x)
    jax.vmap = lambda f: lambda values: values
    jnp = types.ModuleType("jax.numpy")
    jnp.asarray, jnp.uint32 = np.asarray, np.uint32
    monkeypatch.setitem(sys.modules, "jax", jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", jnp)
    cora = types.ModuleType("cora"); cora.__path__ = []
    reconfiguration = types.ModuleType("cora.reconfiguration"); reconfiguration.__path__ = []
    physical = types.ModuleType("cora.reconfiguration.physical")
    prospective = types.ModuleType("cora.reconfiguration.prospective_brasier")
    class Adapter:
        def __init__(self, *args):
            self.states = [(np.int64(i), np.int64(0)) for i in range(36)]
            self.features = np.zeros((36, 11)); self.baseline = 0
            self.assignments = np.arange(72).reshape(36, 2)
            self.low, self.high = 0.0, 1.0
            self.env, self.policy = object(), object()
            self.costs = np.zeros(36); self.targets = tuple(range(36))
            self.bound_provenance = {"test": "synthetic"}
    physical.NativeAdapter = Adapter
    physical.load_brasier = lambda: None
    prospective.fixed_experiments = lambda *args: list(range(11))
    prospective.partition_seeds = lambda *args: {"calibration": [0], "observations": list(range(1, 2817)),
                                               "reference": list(range(10000, 14096))}
    brasier = types.ModuleType("brasier"); brasier.__path__ = []
    organization = types.ModuleType("brasier.organization")
    organization.make_evaluator = lambda *args, **kwargs: (
        lambda assignments, keys, **kw: {"return": np.zeros((len(assignments), len(keys)))})
    for name, module in (("cora", cora), ("cora.reconfiguration", reconfiguration),
                         ("cora.reconfiguration.physical", physical),
                         ("cora.reconfiguration.prospective_brasier", prospective),
                         ("brasier", brasier), ("brasier.organization", organization)):
        monkeypatch.setitem(sys.modules, name, module)
    path = VERIFY.DEFAULT_ARCHIVE / "scripts" / "run_brasier_external_cohort.py"
    spec = importlib.util.spec_from_file_location("brasier_archive_worker_test", path)
    module = importlib.util.module_from_spec(spec)
    old_bytecode = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = old_bytecode
    return module


def test_manifest_serialization_handles_nested_numpy_integers_without_simulation(tmp_path, monkeypatch):
    worker = load_worker_with_stub_simulator(monkeypatch)
    protocol = VERIFY.DEFAULT_ARCHIVE / "configs" / "brasier_external_cohort_v1_seal.json"
    seed = json.loads(protocol.read_text())["seeds"]["forecast_day"][0]
    out = tmp_path / "unit"
    worker.run(protocol, "forecast_day", seed, out)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["states"][3] == [3, 0]
    assert manifest["bank_sha256"] == worker.digest(out / "banks.npz")
    with np.load(out / "banks.npz", allow_pickle=False) as data:
        assert data["observations_normalized_return"].shape == (11, 2816)
        assert data["reference_normalized_return"].shape == (36, 4096)
    with pytest.raises(TypeError):
        json.dumps({"unsupported": object()}, default=worker.json_numpy_integer)
    with pytest.raises(ValueError):
        json.dumps({"nonfinite": float("nan")}, allow_nan=False, default=worker.json_numpy_integer)

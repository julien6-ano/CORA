"""Check BRASIER source selection without constructing a simulator."""
import hashlib
import importlib
import sys
from pathlib import Path
from types import ModuleType

import pytest

from cora.reconfiguration import brasier_external, physical


@pytest.fixture
def external_checkout(tmp_path, monkeypatch):
    root = tmp_path / "brasier-checkout"
    package = root / "src" / "brasier"
    package.mkdir(parents=True)
    for name in ("__init__.py", "engine.py", "env.py", "organization.py", "policies.py"):
        (package / name).write_text(f"# {name}\n", encoding="utf-8")
    (package / "render").mkdir()
    (package / "render" / "__init__.py").write_text("# render\n", encoding="utf-8")
    expected = {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in package.rglob("*.py")
    }
    monkeypatch.setattr(brasier_external, "_ENGINE_SHA256", expected)
    monkeypatch.setenv("CORA_BRASIER_DIR", str(root))
    monkeypatch.syspath_prepend(str(root / "src"))
    monkeypatch.delitem(sys.modules, "brasier", raising=False)
    monkeypatch.delitem(sys.modules, "brasier.cora_bridge", raising=False)
    yield root
    sys.modules.pop("brasier.cora_bridge", None)
    sys.modules.pop("brasier", None)


def test_external_checkout_exposes_local_cora_adapter(external_checkout):
    module = physical.load_brasier()
    assert Path(module.__file__).resolve().is_relative_to(external_checkout)
    adapter = Path(brasier_external.__file__).with_name("brasier_adapter")
    spec = importlib.util.find_spec("brasier.cora_bridge")
    assert Path(spec.origin).resolve() == (adapter / "cora_bridge.py").resolve()


def test_external_adapter_imports_with_stubbed_simulator(external_checkout, monkeypatch):
    physical.load_brasier()
    env = ModuleType("brasier.env")
    env.Brasier = type("Brasier", (), {})
    env.EnvConfig = type("EnvConfig", (), {})
    organization = ModuleType("brasier.organization")
    organization.OrgSpec = type("OrgSpec", (), {})
    monkeypatch.setitem(sys.modules, "jax", ModuleType("jax"))
    monkeypatch.setitem(sys.modules, "brasier.env", env)
    monkeypatch.setitem(sys.modules, "brasier.organization", organization)
    monkeypatch.setitem(sys.modules, "brasier.mapgen", ModuleType("brasier.mapgen"))
    bridge = importlib.import_module("brasier.cora_bridge")
    assert set(bridge.SCENARIOS) == {"forecast_day", "open_season"}


@pytest.mark.parametrize("change", ["changed", "missing", "extra"])
def test_external_checkout_rejects_source_changes(external_checkout, change):
    package = external_checkout / "src" / "brasier"
    if change == "changed":
        (package / "engine.py").write_text("# altered\n", encoding="utf-8")
    elif change == "missing":
        (package / "engine.py").unlink()
    else:
        (package / "unexpected.py").write_text("# extra\n", encoding="utf-8")
    with pytest.raises(ValueError, match="pinned source|missing or unexpected"):
        physical.load_brasier()
    assert "brasier" not in sys.modules


def test_external_checkout_rejects_a_previously_imported_package(external_checkout, monkeypatch):
    foreign = ModuleType("brasier")
    foreign.__file__ = str(external_checkout.parent / "foreign" / "__init__.py")
    foreign.__path__ = []
    monkeypatch.setitem(sys.modules, "brasier", foreign)
    with pytest.raises(ValueError, match="different BRASIER dependency"):
        physical.load_brasier()


def test_external_checkout_rejects_a_package_elsewhere_under_src(external_checkout, monkeypatch):
    foreign = ModuleType("brasier")
    foreign.__file__ = str(external_checkout / "src" / "other.py")
    foreign.__spec__ = importlib.util.spec_from_file_location("brasier", foreign.__file__)
    foreign.__path__ = [str(external_checkout / "src" / "brasier")]
    monkeypatch.setitem(sys.modules, "brasier", foreign)
    with pytest.raises(ValueError, match="different BRASIER dependency"):
        physical.load_brasier()


@pytest.mark.parametrize("name", ["env", "organization", "policies", "cora_bridge"])
def test_external_checkout_rejects_foreign_preloaded_submodules(external_checkout, monkeypatch, name):
    physical.load_brasier()
    foreign = ModuleType(f"brasier.{name}")
    foreign.__file__ = str(external_checkout / "src" / "foreign.py")
    foreign.__spec__ = importlib.util.spec_from_file_location(foreign.__name__, foreign.__file__)
    monkeypatch.setitem(sys.modules, foreign.__name__, foreign)
    with pytest.raises(ValueError, match="BRASIER (dependency|module)"):
        physical.load_brasier()


def test_external_checkout_rejects_foreign_package_search_path(external_checkout):
    package = physical.load_brasier()
    package.__path__.append(str(external_checkout.parent / "foreign"))
    with pytest.raises(ValueError, match="unverified import paths"):
        physical.load_brasier()


def test_external_checkout_rejects_foreign_subpackage_search_path(external_checkout):
    physical.load_brasier()
    render = importlib.import_module("brasier.render")
    try:
        render.__path__.append(str(external_checkout.parent / "foreign"))
        with pytest.raises(ValueError, match="unverified import paths"):
            physical.load_brasier()
    finally:
        sys.modules.pop("brasier.render", None)


def test_external_checkout_rejects_unknown_preloaded_submodule(external_checkout, monkeypatch):
    physical.load_brasier()
    foreign = ModuleType("brasier.unknown")
    foreign.__file__ = str(external_checkout / "src" / "brasier" / "unknown.py")
    monkeypatch.setitem(sys.modules, foreign.__name__, foreign)
    with pytest.raises(ValueError, match="Unverified BRASIER module"):
        physical.load_brasier()


def test_external_checkout_rejects_forged_submodule_spec(external_checkout, monkeypatch):
    physical.load_brasier()
    foreign = ModuleType("brasier.engine")
    foreign.__file__ = str(external_checkout / "src" / "brasier" / "engine.py")
    foreign.__spec__ = importlib.util.spec_from_file_location(
        foreign.__name__, external_checkout / "src" / "foreign.py"
    )
    monkeypatch.setitem(sys.modules, foreign.__name__, foreign)
    with pytest.raises(ValueError, match="different BRASIER dependency"):
        physical.load_brasier()


def test_external_checkout_accepts_preloaded_verified_submodule(external_checkout):
    physical.load_brasier()
    engine = importlib.import_module("brasier.engine")
    try:
        assert physical.load_brasier() is sys.modules["brasier"]
        assert engine is sys.modules["brasier.engine"]
    finally:
        sys.modules.pop("brasier.engine", None)


def test_external_checkout_rejects_an_altered_cora_adapter(external_checkout, monkeypatch):
    monkeypatch.setattr(brasier_external, "_BRIDGE_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="adapter differs"):
        physical.load_brasier()
    assert "brasier" not in sys.modules


def test_historical_snapshot_still_checks_its_manifest(tmp_path, monkeypatch):
    root = tmp_path / "cora"
    package = root / "third_party" / "brasier" / "src" / "brasier"
    package.mkdir(parents=True)
    source = package / "__init__.py"
    source.write_text("# historical snapshot\n", encoding="utf-8")
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    provenance = package.parent.parent / "CORA_PROVENANCE.json"
    provenance.write_text(
        '{"files": {"src/brasier/__init__.py": "' + expected + '"}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(physical, "ROOT", root)
    monkeypatch.delenv("CORA_BRASIER_DIR", raising=False)
    monkeypatch.syspath_prepend(str(package.parent))
    monkeypatch.delitem(sys.modules, "brasier", raising=False)
    try:
        assert Path(physical.load_brasier().__file__).resolve() == source.resolve()
        source.write_text("# changed snapshot\n", encoding="utf-8")
        with pytest.raises(ValueError, match="differs from pinned source"):
            physical.load_brasier()
    finally:
        sys.modules.pop("brasier", None)


def test_missing_historical_snapshot_explains_external_setup(tmp_path, monkeypatch):
    monkeypatch.delenv("CORA_BRASIER_DIR", raising=False)
    monkeypatch.setattr(physical, "ROOT", tmp_path)
    with pytest.raises(FileNotFoundError, match="CORA_BRASIER_DIR"):
        physical.load_brasier()

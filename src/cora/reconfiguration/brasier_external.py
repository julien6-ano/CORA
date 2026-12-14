"""Load a separately distributed BRASIER checkout with a verified engine.

The expected Python files match the simulator snapshot used by CORA. The
checkout's documentation and packaging metadata differ from that snapshot;
this verification does not make historical source seals valid again.
"""
from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
import sys


_ENGINE_SHA256 = {
    "src/brasier/__init__.py": "39e4d5eb75ec5cc09a1e90ef1cb7dc1ca0a116c6c907752ce10bdbc70c5c5425",
    "src/brasier/_compat.py": "235e8fefe39b39c4860d89e339c11b21da0dc2490923a8e03606e20827f3d8da",
    "src/brasier/demo.py": "ce97e6f7e0166279b7e96b22862336aa84a8831bc86dedf7a09506d6d4b9d5aa",
    "src/brasier/env.py": "a69bb6913118c6061978c3701844e3b1907998a8bb61f49c8c818b23d30e096d",
    "src/brasier/mapgen.py": "c4c22d6f29646d904326a8ecfee2bf406f4680e1e75e9e490ffc89ec7f0cc973",
    "src/brasier/organization.py": "7a08a27442cb0ad0575c9bece4a53c687c3e629cdf76a96859658c622577b3fc",
    "src/brasier/policies.py": "67d05b900014715ee194cd3465a4d92d66a6fa795a047af256245eb519a2a18a",
    "src/brasier/render/__init__.py": "88f84a6d0585f83e153f66bce2339f92db7779671a97aadb78769c18a1e0b6cd",
    "src/brasier/render/font.py": "d09062efb07d82683e17bbebe7cb5655ed1802f851b7ca9590132d15dbd9c3f4",
    "src/brasier/render/renderer.py": "d4187d66306a5711553a254c10a0e1a0f60fbffa81e6aa7429f25e595e079b90",
    "src/brasier/render/sprites.py": "24333465ce04a3c1b4e37a91b73168df80ad45759a7a7db5effed5adbc8c6433",
    "src/brasier/terrain.py": "4240aaa8bee5c3b3297659c9df5da5001295a481036e0f09bc51cd0ff827659a",
}
_BRIDGE_SHA256 = "87dc003cdd28bf343f6b2ca33cd86d972074e24a9fbc5b939773d6743a93f7bf"


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _validate_loaded_modules(root: Path, package: Path, adapter: Path) -> None:
    """Reject cached BRASIER modules outside the verified source tree."""
    bridge = adapter / "cora_bridge.py"
    for name, module in tuple(sys.modules.items()):
        if name != "brasier" and not name.startswith("brasier."):
            continue
        if name == "brasier":
            expected = package / "__init__.py"
        elif name == "brasier.cora_bridge":
            expected = bridge
        else:
            rel = "src/" + name.replace(".", "/")
            if rel + ".py" in _ENGINE_SHA256:
                expected = root / (rel + ".py")
            elif rel + "/__init__.py" in _ENGINE_SHA256:
                expected = root / (rel + "/__init__.py")
            else:
                raise ValueError(f"Unverified BRASIER module was already imported: {name}")
        origin = getattr(getattr(module, "__spec__", None), "origin", None)
        filename = getattr(module, "__file__", None)
        if (not filename or not origin
                or Path(filename).resolve() != expected.resolve()
                or Path(origin).resolve() != expected.resolve()):
            raise ValueError(f"A different BRASIER dependency was already imported: {name}")
        paths = getattr(module, "__path__", None)
        if name == "brasier":
            allowed = {package.resolve(), adapter.resolve()}
            resolved = {Path(p).resolve() for p in paths} if paths is not None else set()
            if package.resolve() not in resolved or not resolved <= allowed:
                raise ValueError("BRASIER package has unverified import paths")
        elif paths is not None:
            if (expected.name != "__init__.py"
                    or {Path(p).resolve() for p in paths} != {expected.parent.resolve()}):
                raise ValueError(f"BRASIER module has unverified import paths: {name}")


def load_external_brasier(directory: str):
    """Verify a checkout, then expose CORA's adapter as ``brasier.cora_bridge``."""
    root = Path(directory).expanduser().resolve()
    package = root / "src" / "brasier"
    if not package.is_dir():
        raise ValueError(f"BRASIER checkout has no src/brasier package: {root}")
    actual = {p.relative_to(root).as_posix() for p in package.rglob("*.py")}
    if actual != set(_ENGINE_SHA256):
        raise ValueError("BRASIER checkout has missing or unexpected Python files")
    for name, expected in _ENGINE_SHA256.items():
        path = root / name
        if not path.resolve().is_relative_to(root) or _digest(path) != expected:
            raise ValueError(f"BRASIER dependency differs from the pinned source: {name}")

    adapter = Path(__file__).with_name("brasier_adapter")
    bridge = adapter / "cora_bridge.py"
    if _digest(bridge) != _BRIDGE_SHA256:
        raise ValueError("CORA BRASIER adapter differs from the pinned source")
    _validate_loaded_modules(root, package, adapter)
    source = root / "src"
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    module = importlib.import_module("brasier")
    _validate_loaded_modules(root, package, adapter)
    module.__path__ = [str(package), str(adapter)]
    return module

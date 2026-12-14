import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jaxmarl
import pytest
from omegaconf import OmegaConf

from cora.env_wrapper import OrganizationWrapper
from cora.ippo_adapter import ROOT
from cora.organization import OrganizationSpec


@pytest.fixture(autouse=True)
def isolate_precision_lifecycle_fixture(request, monkeypatch):
    """The frozen tiny fixture must not exempt the real assessment's pilot.

    Preserve the exact test source captured before that pilot existed. Its
    synthetic seed ranges have no relationship to the real pilot archive.
    Clear only that inherited test configuration; the two explicit historical
    collision tests still exercise their real scanners and declared archives.
    No scientific runner or archive is patched by this fixture.
    """
    if request.node.path.name != "test_precision_augmentation_study.py":
        return
    original = request.module.tiny_protocol
    def isolated():
        cfg = original()
        cfg["allowed_pilot_archives"] = []
        return cfg
    monkeypatch.setattr(request.module, "tiny_protocol", isolated)


@pytest.fixture(scope="session")
def env():
    return OrganizationWrapper(jaxmarl.make("MPE_simple_spread_v3"), OrganizationSpec())


@pytest.fixture
def config(tmp_path):
    cfg = OmegaConf.to_container(OmegaConf.load(ROOT / "configs/poc.yaml"))
    cfg["output"] = str(tmp_path)
    return cfg


import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "gpu2replay", Path(__file__).parents[1] / "scripts/replay_native_resident_gpu2_isolated.py"
)
# Loaded via repository module in GFM environment to preserve existing scripts imports.
from scripts import replay_native_resident_gpu2_isolated as worker


def test_gpu_binding_before_artifact_access(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-other")
    monkeypatch.setattr(worker, "checked", lambda spec: pytest.fail("Artifact read"))
    with pytest.raises(PermissionError):
        worker.validate({})


def test_exclusive_resource_floor_before_and_after_residency(monkeypatch):
    from scripts import run_w35_native_dense_fallback_gpu5 as resources

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    seen = []

    def gate(config):
        assert resources.GPU5_UUID == worker.GPU2 and config["shared_gpu_allowed"] is False
        seen.append(config["minimum_free_mib"])

    monkeypatch.setattr(resources, "require_gpu5", gate)
    worker.resource_gate({})
    worker.resource_gate({}, resident=True)
    assert seen == [30000, 6000]

import pytest

from scripts import replay_native_streaming_gpu3 as worker


def registration():
    return {
        "status": "NATIVE_BF16_STREAM_REPLAY_REGISTERED",
        "test_allowed": False,
        "gpu_uuid": worker.GPU3,
        "parent_registration": {"path": "parent", "sha256": "sha"},
        "implementation": [],
        "minimum_free_mib": 6000,
    }


def test_gpu3_registration_checked_before_artifacts(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", worker.GPU3)
    monkeypatch.setattr(worker, "checked", lambda spec: spec["path"])
    worker.validate_registration(registration())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-other")
    monkeypatch.setattr(worker, "checked", lambda spec: pytest.fail("Artifact read"))
    with pytest.raises(PermissionError):
        worker.validate_registration(registration())


@pytest.mark.parametrize(
    "field,value", [("test_allowed", True), ("gpu_uuid", "GPU-other"), ("status", "UNREGISTERED")]
)
def test_invalid_registration_is_rejected(monkeypatch, field, value):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", worker.GPU3)
    config = registration()
    config[field] = value
    with pytest.raises(PermissionError):
        worker.validate_registration(config)


def test_gpu3_resources_forbid_sharing_and_require_offline(monkeypatch):
    from scripts import run_w35_native_dense_fallback_gpu5 as resources

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    def require(config):
        assert resources.GPU5_UUID == worker.GPU3
        assert config["shared_gpu_allowed"] is False
        raise RuntimeError("GPU5 has foreign processes: [123]")

    monkeypatch.setattr(resources, "require_gpu5", require)
    with pytest.raises(RuntimeError, match="GPU3 has foreign processes"):
        worker.require_gpu3(registration())
    monkeypatch.delenv("HF_HUB_OFFLINE")
    with pytest.raises(OSError, match="requires"):
        worker.require_gpu3(registration())


def test_gpu3_selects_same_archived_public_requests_as_gpu4():
    from scripts import replay_native_streaming_gpu4 as archived

    rows = [
        {"source_category": "a", "answer_mode": "short", "sample_id": "2"},
        {"source_category": "a", "answer_mode": "short", "sample_id": "1"},
        {"source_category": "b", "answer_mode": "choice", "sample_id": "3"},
    ]
    assert worker.positions(rows) == archived.positions(rows) == [1, 2]

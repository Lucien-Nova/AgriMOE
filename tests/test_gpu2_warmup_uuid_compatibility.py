from types import SimpleNamespace
import os
import pytest
from scripts import tune_agrimoe_adaptation_warmup_dev_v2 as uuid_fix
from scripts import run_gpu2_shared_agrimoe_v2 as sharing


def test_uuid_object_and_string_formats_have_same_physical_identity():
    expected = sharing.base.GPU2
    raw = expected.removeprefix("GPU-")
    import uuid

    assert (
        uuid_fix.normalized_gpu_uuid(SimpleNamespace(bytes=list(uuid.UUID(raw).bytes))) == expected
    )
    assert uuid_fix.normalized_gpu_uuid(raw) == expected
    assert uuid_fix.normalized_gpu_uuid(expected) == expected
    with pytest.raises(ValueError):
        uuid_fix.normalized_gpu_uuid("not-a-uuid")
    with pytest.raises(ValueError):
        uuid_fix.normalized_gpu_uuid(None)


def test_same_owner_restart_allowed_but_different_owner_or_low_memory_rejected(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", sharing.base.GPU2)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    c = {
        "approved_owner_uids": [42],
        "memory_fraction": 0.4,
        "load_min_free_mib": 24000,
        "resident_min_free_mib": 6000,
    }
    monkeypatch.setattr(
        sharing.base.resources, "_gpu_query", lambda: (sharing.base.GPU2, 29000, [123, os.getpid()])
    )
    monkeypatch.setattr(sharing.base, "process_identity", lambda pid: {"uid": 42})
    assert sharing.check_resources(c)["co_tenant_pids"] == [123]
    monkeypatch.setattr(sharing.base, "process_identity", lambda pid: {"uid": 99})
    with pytest.raises(RuntimeError, match="unregistered resource owner"):
        sharing.check_resources(c)
    monkeypatch.setattr(sharing.base, "process_identity", lambda pid: {"uid": 42})
    monkeypatch.setattr(
        sharing.base.resources, "_gpu_query", lambda: (sharing.base.GPU2, 5000, [123])
    )
    with pytest.raises(RuntimeError, match="floor"):
        sharing.check_resources(c, resident=True)

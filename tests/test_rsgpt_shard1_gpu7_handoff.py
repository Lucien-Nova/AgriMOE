import os

import pytest

from scripts import run_rsgpt_shard1_gpu7_handoff as worker


def test_shared_gpu7_only_allows_approved_existing_process(monkeypatch):
    from scripts import run_w35_native_dense_fallback_gpu5 as resource

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    config = {
        "approved_existing_pids": [2038138],
        "shared_gpu_allowed": True,
        "minimum_free_mib": 34000,
        "memory_fraction": 0.67,
    }
    monkeypatch.setattr(
        resource, "_gpu_query", lambda: (worker.GPU7, 35088, [2038138, os.getpid()])
    )

    def gate(c):
        assert resource.GPU5_UUID == worker.GPU7
        assert c["shared_gpu_allowed"] is True
        return {"free_mib": 35088}

    monkeypatch.setattr(resource, "require_gpu5", gate)
    assert worker.resources(config)["free_mib"] == 35088
    monkeypatch.setattr(resource, "_gpu_query", lambda: (worker.GPU7, 35088, [2038138, 9999999]))
    with pytest.raises(RuntimeError, match="Unregistered extra"):
        worker.resources(config)


def test_upstream_still_gpu5_but_shard1_target_is_gpu7():
    assert worker.GPU5 == "GPU-6277c062-34f6-99c8-c94b-728ea2a63b82"
    assert worker.GPU7 == "GPU-1de8deba-8f38-86a3-1300-f9fbf0d5527b"

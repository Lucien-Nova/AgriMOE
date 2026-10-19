import os
import pytest
from scripts import run_gpu2_shared_agrimoe as worker


def test_approved_co_tenant_and_memory_floors(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", worker.GPU2)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    spec = {"pid": 123, "uid": 42, "start_ticks": "100"}
    config = {
        "approved_processes": [spec],
        "load_min_free_mib": 24000,
        "resident_min_free_mib": 6000,
        "memory_fraction": 0.4,
    }
    monkeypatch.setattr(worker, "process_identity", lambda pid: spec)
    monkeypatch.setattr(
        worker.resources, "_gpu_query", lambda: (worker.GPU2, 29667, [123, os.getpid()])
    )
    assert worker.check_resources(config)["co_tenant_pids"] == [123]
    monkeypatch.setattr(
        worker.resources, "_gpu_query", lambda: (worker.GPU2, 13000, [123, os.getpid()])
    )
    worker.check_resources(config, resident=True)
    with pytest.raises(RuntimeError, match="floor"):
        worker.check_resources(config)
    monkeypatch.setattr(worker.resources, "_gpu_query", lambda: (worker.GPU2, 30000, [999]))
    with pytest.raises(RuntimeError, match="Unregistered"):
        worker.check_resources(config)


def test_pid_reuse_is_not_sharing_authorization(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", worker.GPU2)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    config = {
        "approved_processes": [{"pid": 123, "uid": 42, "start_ticks": "old"}],
        "load_min_free_mib": 24000,
        "resident_min_free_mib": 6000,
        "memory_fraction": 0.4,
    }
    monkeypatch.setattr(
        worker, "process_identity", lambda pid: {"pid": 123, "uid": 42, "start_ticks": "new"}
    )
    monkeypatch.setattr(worker.resources, "_gpu_query", lambda: (worker.GPU2, 30000, [123]))
    with pytest.raises(RuntimeError, match="Unregistered"):
        worker.check_resources(config)

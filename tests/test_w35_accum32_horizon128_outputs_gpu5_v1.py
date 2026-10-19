from __future__ import annotations

import os

import pytest

from scripts import evaluate_w35_accum32_horizon128_outputs as original
from scripts import evaluate_w35_accum32_horizon128_outputs_gpu5_v1 as gpu5


def test_relocation_changes_only_device_and_fresh_paths() -> None:
    relocated = gpu5.relocated_fixed(original.FIXED)
    changed = {key for key in relocated if relocated[key] != original.FIXED[key]}
    assert changed == {"gpu_uuid", "output", "logdir", "gpu_lock"}
    assert relocated["gpu_uuid"] == gpu5.GPU_UUID
    assert relocated["output"] == gpu5.OUTPUT
    assert relocated["logdir"] == gpu5.LOGDIR
    assert relocated["gpu_lock"] == gpu5.LOGDIR + "/run.lock"


def test_relocation_binds_wrapper_and_test_before_original_sources() -> None:
    relocated = gpu5.relocated_implementation(original.IMPLEMENTATION)
    assert relocated[:2] == (gpu5.SCRIPT, gpu5.TEST)
    assert relocated[2:] == original.IMPLEMENTATION


def test_historical_public_loader_restores_gpu5_visibility(monkeypatch) -> None:
    observed = {}

    def fake_loader(path, digest, mode):
        observed["visibility"] = os.environ["CUDA_VISIBLE_DEVICES"]
        return path, digest, mode

    monkeypatch.setattr(gpu5, "_historical_public_loader", fake_loader)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", gpu5.GPU_UUID)
    result = gpu5.load_historical_public_registration("p", "d", "gpu")
    assert result == ("p", "d", "gpu")
    assert observed["visibility"] == gpu5.HISTORICAL_GPU_UUID
    assert os.environ["CUDA_VISIBLE_DEVICES"] == gpu5.GPU_UUID


def test_gpu5_guard_accepts_empty_registered_device(monkeypatch) -> None:
    config = gpu5.relocated_fixed(original.FIXED)
    config["allowed_cotenant_suite"] = {"marker": "suite"}
    calls = []

    def fake_check_output(command, text):
        calls.append(command)
        if "--query-gpu=uuid,memory.free" in command:
            return f"{gpu5.GPU_UUID}, 45475\n"
        return ""

    monkeypatch.setattr(gpu5.subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(gpu5, "root_identity", lambda binding: {"valid": False})
    monkeypatch.setattr(
        gpu5,
        "resource_readiness",
        lambda cfg, free, processes, **kwargs: {
            "ready": free == 45475 and processes == [],
            "free_mib": free,
        },
    )
    result = gpu5.ensure_gpu5(config, starting=True)
    assert result["ready"] is True
    assert calls[0][2] == gpu5.GPU_INDEX


def test_gpu5_guard_rejects_resource_failure(monkeypatch) -> None:
    config = gpu5.relocated_fixed(original.FIXED)
    config["allowed_cotenant_suite"] = {"marker": "suite"}

    def fake_check_output(command, text):
        if "--query-gpu=uuid,memory.free" in command:
            return f"{gpu5.GPU_UUID}, 1000\n"
        return ""

    monkeypatch.setattr(gpu5.subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(gpu5, "root_identity", lambda binding: {"valid": False})
    monkeypatch.setattr(
        gpu5,
        "resource_readiness",
        lambda *args, **kwargs: {"ready": False, "free_mib": 1000},
    )
    with pytest.raises(RuntimeError, match="GPU5 no longer safely available"):
        gpu5.ensure_gpu5(config, starting=True)

from __future__ import annotations

import os

from scripts import evaluate_w35_accum32_horizon128_outputs as original
from scripts import evaluate_w35_accum32_horizon128_outputs_gpu5_v2 as gpu5


def test_v2_changes_only_device_and_fresh_paths() -> None:
    relocated = gpu5.relocated_fixed(original.FIXED)
    changed = {key for key in relocated if relocated[key] != original.FIXED[key]}
    assert changed == {"gpu_uuid", "output", "logdir", "gpu_lock"}
    assert relocated["gpu_uuid"] == gpu5.GPU_UUID
    assert relocated["output"] == gpu5.OUTPUT
    assert relocated["logdir"] == gpu5.LOGDIR


def test_v2_binds_corrected_adapter_and_consumed_prior_source() -> None:
    relocated = gpu5.relocated_implementation(original.IMPLEMENTATION)
    assert relocated[:3] == (gpu5.SCRIPT, gpu5.TEST, gpu5.PRIOR_SCRIPT)
    assert relocated[3:] == original.IMPLEMENTATION


def test_v2_wraps_actual_public_source_loader_and_restores_visibility(monkeypatch) -> None:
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


def test_v2_activation_targets_loader_called_by_original(monkeypatch) -> None:
    monkeypatch.setattr(original, "FIXED", dict(original.FIXED))
    monkeypatch.setattr(original, "IMPLEMENTATION", tuple(original.IMPLEMENTATION))
    monkeypatch.setattr(original, "require_exited", lambda entry: None)
    monkeypatch.setattr(original.source, "load_registration", lambda *args: None)
    monkeypatch.setattr(original.training_runner, "ensure_gpu", lambda *args, **kwargs: None)
    gpu5.activate_relocation()
    assert original.source.load_registration is gpu5.load_historical_public_registration
    assert original.training_runner.ensure_gpu is gpu5.prior.ensure_gpu5

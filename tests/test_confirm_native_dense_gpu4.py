from pathlib import Path

import pytest

from scripts.confirm_native_dense_gpu4 import blind_donors, claim, validate


def test_gpu4_registration_required_before_reading_labels(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-other")
    with pytest.raises(PermissionError):
        validate(
            {
                "status": "NATIVE_DENSE_GPU4_CONFIRMATION_REGISTERED",
                "test_allowed": False,
                "gpu_uuid": "GPU-other",
            }
        )


def test_one_use_markers_and_public_only_donors(tmp_path: Path):
    marker = tmp_path / "started.json"
    claim(marker, {"stage": "start"})
    with pytest.raises(FileExistsError):
        claim(marker, {"stage": "again"})
    rows = [
        {"image_sha256": str(i), "public_subtype": "health" if i < 10 else "named"}
        for i in range(20)
    ]
    donors = blind_donors(rows, 8)
    assert all(
        i != j and rows[i]["public_subtype"] == rows[j]["public_subtype"]
        for i, j in enumerate(donors)
    )
    assert donors == blind_donors(rows, 8)
    assert sorted(donors) == list(range(20))


def test_semantic_scoring_is_uniform_and_uses_all_four_arms():
    from scripts.confirm_native_dense_gpu4 import score

    rows = [
        {
            "sample_id": str(i),
            "public_subtype": ("health" if i < 2 else "direct" if i < 4 else "named"),
            "asked_crop": "cherry",
        }
        for i in range(6)
    ]
    refs = {
        str(i): {"answer": a, "semantic_label": a}
        for i, a in enumerate(["healthy", "diseased", "tomato", "apple", "yes", "no"])
    }
    values = {
        "native": ["Healthy", "Healthy", "Corn", "Corn", "No", "No"],
        "adapted": ["Healthy", "Diseased", "This is a tomato plant.", "Apple", "Yes", "No"],
        "adapted_no_image": ["Healthy", "Healthy", "Corn", "Corn", "No", "No"],
        "adapted_wrong_image": ["Healthy", "Healthy", "Corn", "Corn", "No", "No"],
    }
    pred = {
        k: [{"sample_id": str(i), "prediction": s} for i, s in enumerate(v)]
        for k, v in values.items()
    }
    metrics, gates = score(rows, refs, pred, 4)
    assert metrics["arms"]["adapted"]["semantic_macro"] == 1.0
    assert all(gates.values())
    assert metrics["arms"]["adapted"]["raw_strict"] < 1.0


def test_only_pre_inference_memory_shortage_is_retryable(monkeypatch):
    from scripts import run_w35_native_dense_fallback_gpu5 as resources
    from scripts.confirm_native_dense_gpu4 import ResourceUnavailable, capacity_gate

    def shortage(config):
        raise RuntimeError("GPU4 has only10000 MiB free; need18000 MiB")

    monkeypatch.setattr(resources, "require_gpu5", shortage)
    with pytest.raises(ResourceUnavailable):
        capacity_gate({})

    def other_failure(config):
        raise RuntimeError("Device query failed")

    monkeypatch.setattr(resources, "require_gpu5", other_failure)
    with pytest.raises(RuntimeError, match="query"):
        capacity_gate({})


def test_direct_loader_binds_all_shards_to_single_gpu_without_whole_model_move(monkeypatch):
    from types import SimpleNamespace

    import transformers

    from scripts.confirm_native_dense_gpu4 import load_native_direct

    seen = {}

    class Model:
        config = SimpleNamespace(use_cache=False)

        def requires_grad_(self, value):
            seen["requires_grad"] = value
            return self

        def eval(self):
            return self

        def to(self, *args, **kwargs):
            raise AssertionError("Whole-model move must not be used")

    def load(*args, **kwargs):
        seen.update(kwargs)
        return Model()

    monkeypatch.setattr(transformers.Qwen2_5_VLForConditionalGeneration, "from_pretrained", load)
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **kw: object())
    adapter = load_native_direct(Path("/model"))
    assert seen["device_map"] == {"": "cuda:0"} and seen["local_files_only"] is True
    assert seen["requires_grad"] is False and adapter.model.config.use_cache is True


def test_first_model_load_oom_does_not_consume_confirmation_images(monkeypatch, tmp_path):
    import torch

    import scripts.confirm_native_dense_gpu4 as worker

    rows = [
        {"image_sha256": str(i), "public_subtype": "health", "sample_id": str(i)} for i in range(2)
    ]
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    monkeypatch.setattr(worker, "capacity_gate", lambda config: None)
    monkeypatch.setattr(
        worker,
        "validate",
        lambda config: ({"model_root": "model", "adapter_dir": "adapter"}, {}, rows),
    )
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *a, **kw: None)

    def oom(*args, **kwargs):
        raise torch.OutOfMemoryError("Concurrent allocation")

    monkeypatch.setattr(worker, "load_native_direct", oom)
    with pytest.raises(worker.ResourceUnavailable, match="before any"):
        worker.run({"output": "result", "seed": 4, "memory_fraction": 0.4}, "sha")
    assert not (tmp_path / "result").exists()

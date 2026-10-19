import json
import sys
from types import SimpleNamespace

import torch
from torch import nn

from scripts import replay_native_streaming_gpu3_v2 as worker


def test_replay_survives_replaced_inference_meta_placeholders(tmp_path, monkeypatch):
    import agrimoe.models.language.native_bf16_streaming as loader
    from scripts import confirm_native_dense_gpu4 as original

    rows = [
        {"sample_id": str(i), "source_category": str(i), "answer_mode": "short"} for i in range(5)
    ]
    predictions = [{"sample_id": str(i), "prediction": "archived"} for i in range(5)]
    public = tmp_path / "public.json"
    public.write_text(json.dumps({"records": rows}))
    archive = tmp_path / "archive.json"
    archive.write_text(json.dumps({"records": predictions}))
    freeze = tmp_path / "freeze.json"
    freeze.write_text(
        json.dumps(
            {
                "files": {},
                "official_model_files": {},
                "model_root": "/model",
                "adapter_dir": "/adapter",
            }
        )
    )
    config = {
        "status": "NATIVE_BF16_STREAM_REPLAY_REGISTERED",
        "test_allowed": False,
        "gpu_uuid": worker.GPU3,
        "parent_registration": {"path": str(public), "sha256": "parent"},
        "implementation": [],
        "public_requests": {"path": str(public)},
        "freeze_manifest": {"path": str(freeze)},
        "archived_predictions": {a: {"path": str(archive)} for a in ("native", "native_lora")},
        "minimum_free_mib": 6000,
        "memory_fraction": 0.14,
        "output": "replay",
    }
    registration = tmp_path / "config.json"
    registration.write_text(json.dumps(config))
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    monkeypatch.setattr(worker, "checked", lambda spec: tmp_path / spec["path"])
    monkeypatch.setattr(worker, "require_gpu3", lambda config: None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", worker.GPU3)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (30 * 2 ** 30, 45 * 2 ** 30))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)

    def load(*args):
        model = nn.Module()
        model.layer = nn.Linear(2, 2, bias=False).requires_grad_(False)
        stored = model.layer.weight.detach().clone()
        model.layer.weight = nn.Parameter(
            torch.empty_like(stored, device="meta"), requires_grad=False
        )
        model.layer._hf_hook = SimpleNamespace(offload=True, weights_map={"weight": stored})
        model.eval()
        return SimpleNamespace(model=model)

    def generate(adapter, selected):
        with torch.inference_mode():
            adapter.model.layer.weight = nn.Parameter(
                torch.empty_like(adapter.model.layer.weight), requires_grad=False,
            )
        return [{"sample_id": r["sample_id"], "prediction": "archived"} for r in selected]

    monkeypatch.setattr(loader, "load_native_bf16_streaming", load)
    monkeypatch.setattr(original, "generate", generate)
    monkeypatch.setattr(
        sys,
        "argv",
        ["replay", "--config", str(registration), "--sha256", worker.digest(registration)],
    )
    worker.main()
    report = json.loads((tmp_path / "replay/replay_report.json").read_text())
    assert report["passed"] is True
    assert report["gpu_uuid"] == worker.GPU3
    assert report["reference_answers_read"] is False
    assert report["new_confirmation_cohort_consumed"] is False
    assert all(
        r["exact_matches"] == 5 and r["frozen_weights_unchanged"]
        for r in report["results"].values()
    )

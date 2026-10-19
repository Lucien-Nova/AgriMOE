"""CPU contract tests for the public-route pilot; no model/data/GPU execution."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from torch import nn

from agrimoe.data import VisionLanguageSample
from agrimoe.data.semantics import AgriculturalSemantics
from agrimoe.data.stage2 import Stage2Sample
from scripts import tune_agrimoe_public_routes_dev as runner


def test_fixed_contract_and_progress():
    assert runner.ARMS == ("dense", "token_moe", "public_semantic_moe")
    assert runner.BUDGET["updates_per_arm"] == 32
    assert runner.BUDGET["micro_batch"] == 4
    assert runner.BUDGET["accumulation"] == 32
    assert runner.BUDGET["train_exposures_per_arm"] == 4096
    assert runner.global_progress(1) == pytest.approx(188 / 751)
    assert runner.global_progress(32) == pytest.approx(219 / 751)
    assert runner.semantic_progress(1, "public_semantic_moe") == 0
    assert runner.semantic_progress(8, "public_semantic_moe") == 1
    assert runner.semantic_progress(1, "token_moe") == 0


def test_gpu_uuid_uses_normalized_v2_api(monkeypatch):
    monkeypatch.setattr(
        "scripts.tune_agrimoe_adaptation_warmup_dev_v2.normalized_gpu_uuid",
        lambda value: "GPU-01234567-89ab-cdef-0123-456789abcdef",
    )
    assert runner.normalize_gpu_uuid("bare") == "GPU-01234567-89ab-cdef-0123-456789abcdef"


def _sample():
    semantics = AgriculturalSemantics(
        task_id=2, task_description="identify the task", crop=("rice",), disease=("blast",)
    )
    stage2 = Stage2Sample(
        sample_id="cddm::synthetic-rgb",
        visual_tokens=torch.ones(3, 4),
        modality_ids=torch.zeros(3, dtype=torch.long),
        semantics=semantics,
        text_embedding=torch.arange(5, dtype=torch.float32),
    )
    return VisionLanguageSample(stage2, "What is visible?", "rice blast")


def test_sanitizer_only_keeps_task_and_rgb_features():
    cleaned = runner.sanitize_samples([_sample()])[0]
    assert cleaned.question == "What is visible?"
    assert cleaned.answer == "rice blast"
    assert cleaned.stage2.semantics.task_id == 2
    assert cleaned.stage2.semantics.task_description == "identify the task"
    assert all(getattr(cleaned.stage2.semantics, field) is None for field in runner.CONCEPT_FIELDS)
    assert torch.equal(cleaned.stage2.visual_tokens, torch.ones(3, 4))
    assert torch.equal(cleaned.stage2.modality_ids, torch.zeros(3, dtype=torch.long))


def test_sanitizer_rejects_non_rgb_samples():
    sample = _sample()
    stage2 = replace(sample.stage2, modality_ids=torch.ones(3, dtype=torch.long))
    with pytest.raises(ValueError, match="RGB"):
        runner.sanitize_samples([replace(sample, stage2=stage2)])


class TinyWrapped(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared_expert = nn.Linear(2, 2, bias=False)
        self.router = nn.Linear(2, 2, bias=False)
        self.condition_encoder = nn.Linear(2, 2, bias=False)
        self.specialists = nn.ModuleList([nn.Linear(2, 2, bias=False)])


class TinyDecoderLayer(nn.Module):
    def __init__(self, wrapped):
        super().__init__()
        self.mlp = wrapped


class TinyLanguage(nn.Module):
    def __init__(self, wrapped):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([TinyDecoderLayer(wrapped)])


class TinyController:
    def __init__(self, wrapped):
        self.layers = [wrapped]
        self.layer_indices = (0,)


def test_dense_unwrap_is_real_shared_ffn_and_removes_controller():
    wrapped = TinyWrapped()
    model = nn.Module()
    model.language_model = TinyLanguage(wrapped)
    model.moe_controller = TinyController(wrapped)
    checkpoint_names = set(dict(model.named_parameters()))
    audit = runner.unwrap_dense(model, checkpoint_names)
    assert audit["shared_ffn_only"] is True
    assert model.language_model.model.layers[0].mlp is wrapped.shared_expert
    assert model.moe_controller is None
    assert not any(
        token in name
        for name in dict(model.named_parameters())
        for token in ("router", "condition_encoder", "specialists")
    )


def test_compare_is_development_only_and_requires_both_controls():
    def summary(value, task=0.5):
        return {
            "calibration": {
                "macro_dataset_task_token_f1": value,
                "groups": {"rgb::task_0": {"token_f1": task}},
            }
        }

    report = runner.compare_arms(
        {
            "dense": summary(0.1),
            "token_moe": summary(0.11),
            "public_semantic_moe": summary(0.14, 0.49),
        }
    )
    assert report["development_screen"] is True
    assert report["promote"] is False
    assert report["formal_improvement_claim"] is False


def test_dense_optimizer_and_gradient_audit_omit_empty_moe_role():
    model = nn.Module()
    model.bridge = nn.Linear(2, 2, bias=False)
    model.lora = nn.Linear(2, 2, bias=False)
    names = {"bridge": ["bridge.weight"], "lora": ["lora.weight"], "moe": []}
    groups, active = runner.parameter_groups(model, names, "dense")
    assert set(active) == {"bridge", "lora"}
    assert [g["name"] for g in groups] == ["bridge", "lora"]
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    optimizer = torch.optim.AdamW(groups)
    report = runner.audited_step(model, optimizer, active)
    assert set(report["roles"]) == {"bridge", "lora"}
    assert all(v["changed_tensors"] > 0 for v in report["roles"].values())


def test_comparison_rejects_mismatched_tasks_instead_of_ignoring_them():
    base = {"calibration": {"macro_dataset_task_token_f1": 0.3, "groups": {"a": {"token_f1": 0.3}}}}
    public = {
        "calibration": {"macro_dataset_task_token_f1": 0.4, "groups": {"b": {"token_f1": 0.4}}}
    }
    with pytest.raises(ValueError, match="task sets"):
        runner.compare_arms({"dense": base, "token_moe": base, "public_semantic_moe": public})


def test_unwrapped_model_routes_cannot_allocate_without_registered_launcher():
    with pytest.raises(PermissionError, match="shared-resource launcher"):
        runner.resource_check(initial=True)


def test_sanitizer_preserves_unknown_rgb_wavelength_nan_bits():
    sample = _sample()
    wavelengths = torch.full((3,), float("nan"))
    sample = replace(sample, stage2=replace(sample.stage2, token_wavelengths=wavelengths))
    cleaned = runner.sanitize_samples([sample])[0]
    assert cleaned.stage2.token_wavelengths is wavelengths
    assert torch.isnan(cleaned.stage2.token_wavelengths).all()

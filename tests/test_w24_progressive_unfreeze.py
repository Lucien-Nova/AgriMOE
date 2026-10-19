from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts.train_uft_r2s_w24_progressive_unfreeze import (
    WORKSPACE_ROOT,
    checkpoint_identity,
    configure_phase,
    coverage,
    parameter_role,
    resolve_workspace_path,
    validate_non_test_boundary,
    validate_resume_identity,
)


class TinyResidual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_logit = nn.Parameter(torch.zeros(()))
        self.visual_projection = nn.Linear(2, 2, bias=False)
        self.task_gate = nn.Linear(2, 2, bias=False)
        self.base_ffn = nn.Module()
        self.base_ffn.shared_expert = nn.Linear(2, 2, bias=False)
        self.base_ffn.specialists = nn.ModuleList(
            [nn.ModuleDict({"adapter": nn.Sequential(nn.Linear(2, 1), nn.GELU(), nn.Linear(1, 2))})]
        )
        self.base_ffn.router = nn.Linear(2, 2)
        self.base_ffn.condition_encoder = nn.Linear(2, 2)


class TinyDecoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.Linear(2, 2, bias=False)
        self.mlp = TinyResidual()
        self.lora_A = nn.Parameter(torch.zeros(1, 2))


class TinyProgressiveModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stage2_model = nn.Linear(2, 2)
        self.visual_to_language = nn.Linear(2, 2)
        self.language_model = nn.Module()
        self.language_model.layers = nn.ModuleList([TinyDecoderLayer() for _ in range(4)])
        router_layers = [
            SimpleNamespace(router=SimpleNamespace(active_noise=1.0)) for _ in range(2)
        ]
        self.moe_controller = SimpleNamespace(router_locked=False, layers=router_layers)


@pytest.mark.parametrize("project_name", ["AgriMoE", "AgriMOE", "renamed-project"])
def test_workspace_prefixed_output_resolves_before_it_exists(
    tmp_path, monkeypatch, project_name
) -> None:
    from scripts import train_uft_r2s_w24_progressive_unfreeze as trainer

    code_root = tmp_path / project_name
    code_root.mkdir()
    monkeypatch.setattr(trainer, "CODE_ROOT", code_root)
    monkeypatch.setattr(trainer, "WORKSPACE_ROOT", tmp_path)
    path = resolve_workspace_path(f"{project_name}/outputs/not_created_w24")
    assert path == code_root / "outputs/not_created_w24"
    assert not path.exists()


def test_coverage_requires_explicit_modalities() -> None:
    report = coverage(
        [
            {"dataset": "rgb", "task_id": 0, "modality_ids": [0]},
            {"dataset": "spectral", "task_id": 12, "modality_ids": [2]},
        ]
    )
    assert report["task_ids"] == [0, 12]
    assert report["modality_ids"] == [0, 2]


def test_parameter_roles_are_disjoint_and_specific() -> None:
    top = {3}
    assert parameter_role("stage2_model.query.weight", top_decoder_layers=top) == "bridge"
    assert (
        parameter_role(
            "language_model.layers.3.mlp.base_ffn.specialists.0.adapter.0.weight",
            top_decoder_layers=top,
        )
        == "expert_adapter"
    )
    assert (
        parameter_role(
            "language_model.layers.3.mlp.base_ffn.router.weight",
            top_decoder_layers=top,
        )
        == "router"
    )
    assert (
        parameter_role(
            "language_model.layers.3.self_attn.weight", top_decoder_layers=top
        )
        == "top_decoder"
    )


def test_configure_phase_reopens_only_registered_roles() -> None:
    model = TinyProgressiveModel()
    phase = {
        "name": "joint",
        "train_roles": ["bridge", "residual", "lora", "expert_adapter"],
        "top_decoder_layer_count": 0,
        "learning_rates": {
            "bridge": 1e-4,
            "residual": 1e-4,
            "lora": 1e-5,
            "expert_adapter": 1e-4,
        },
    }

    groups, audit = configure_phase(model, phase, decoder_layer_count=4)

    assert {group["name"] for group in groups} == set(phase["train_roles"])
    assert audit["router_locked"] is True
    assert all(layer.router.active_noise == 0.0 for layer in model.moe_controller.layers)
    trainable = {name for name, value in model.named_parameters() if value.requires_grad}
    assert any(name.startswith("stage2_model.") for name in trainable)
    assert any(".lora_A" in name for name in trainable)
    assert any(".specialists.0.adapter." in name for name in trainable)
    assert not any(".base_ffn.router." in name for name in trainable)
    assert not any(".self_attn." in name for name in trainable)


def test_non_test_boundary_rejects_retained_input() -> None:
    clean = {
        "data_boundary": {
            "allowed_partitions": ["train", "development"],
            "test_forwards": 0,
        },
        "training_inputs": {"cache": {"path": "outputs/train_cache.pt"}},
        "evaluation": {"partition": "development"},
    }
    validate_non_test_boundary(clean)
    dirty = {
        **clean,
        "evaluation": {"manifest": "outputs/retained/test.json"},
    }
    with pytest.raises(ValueError, match="forbidden evaluation input"):
        validate_non_test_boundary(dirty)


def test_resume_identity_is_exact() -> None:
    audit = {
        "parents": {"parent": {"sha256": "a"}},
        "training_inputs": {"cache": {"sha256": "b"}},
    }
    identity = checkpoint_identity(
        "protocol", audit, mode="smoke", phase="joint", epoch=0, order_sha="order"
    )
    validate_resume_identity(identity, dict(identity))
    changed = {**identity, "sample_order_sha256": "different"}
    with pytest.raises(ValueError, match="sample_order_sha256"):
        validate_resume_identity(changed, identity)

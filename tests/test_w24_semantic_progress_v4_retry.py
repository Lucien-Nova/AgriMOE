from __future__ import annotations

import torch
from torch import nn

from scripts.train_uft_r2s_w24_semantic_progress_v4_retry import (
    apply_revision4_semantic_phase_contract,
    evaluate_revision4_full_semantic,
)


class Revision4LikeRouter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.token_projection = nn.Linear(2, 2)
        self.task_projection = nn.Linear(2, 2)
        self.semantic_progress = 0.0
        self.active_noise = 1.0


class Revision4LikeLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.router = Revision4LikeRouter()
        self.condition_encoder = nn.Linear(2, 2)
        self.semantic_enabled = False

    def set_semantic_enabled(self, enabled: bool) -> None:
        self.semantic_enabled = enabled
        self.router.semantic_progress = 1.0 if enabled else 0.0


class StaleController(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([Revision4LikeLayer(), Revision4LikeLayer()])
        self.router_locked = False

    def set_training_progress(self, progress: float) -> None:
        del progress
        raise AssertionError("stale controller progress API must not be called")

    def set_router_locked(self, locked: bool = True) -> None:
        del locked
        raise AssertionError("stale controller lock API must not be called")


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.moe_controller = StaleController()


def phase(*, router: bool) -> dict:
    return {
        "name": "router" if router else "decoder",
        "train_roles": ["router"] if router else ["top_decoder"],
        "micro_batch_size": 4 if router else 1,
        "semantic_training_progress": 0.8 if router else 1.0,
    }


def test_retry_uses_revision4_layer_api_and_preserves_role_freeze() -> None:
    model = Model()
    for parameter in model.moe_controller.parameters():
        parameter.requires_grad_(True)

    router_audit = apply_revision4_semantic_phase_contract(model, phase(router=True))

    assert router_audit["semantic_progress_min"] == 1.0
    assert router_audit["active_router_parameter_count"] > 0
    assert model.moe_controller.router_locked is False
    assert all(layer.semantic_enabled for layer in model.moe_controller.layers)

    for parameter in model.moe_controller.parameters():
        parameter.requires_grad_(False)
    decoder_audit = apply_revision4_semantic_phase_contract(model, phase(router=False))
    assert decoder_audit["active_router_parameter_count"] == 0
    assert model.moe_controller.router_locked is True


def test_retry_evaluation_freezes_router_without_stale_controller_api(monkeypatch) -> None:
    model = Model()
    monkeypatch.setattr(
        "scripts.train_uft_r2s_w24_semantic_progress_v4.V1_EVALUATE_MODEL",
        lambda observed, *args, **kwargs: {
            "semantic": [layer.router.semantic_progress for layer in observed.moe_controller.layers]
        },
    )

    result = evaluate_revision4_full_semantic(model)

    assert result["semantic"] == [1.0, 1.0]
    assert model.moe_controller.router_locked is True
    assert all(
        not parameter.requires_grad for parameter in model.moe_controller.parameters()
    )

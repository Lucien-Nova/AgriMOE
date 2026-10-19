from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts.train_uft_r2s_w24_semantic_progress_v4 import (
    _new_audit_state,
    apply_semantic_phase_contract,
    record_training_forward,
    semantic_checks,
    summarize_training_audit,
    validate_semantic_phase,
)
from scripts import train_uft_r2s_w24_semantic_progress_v4 as v4


class FakeRouter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.token_projection = nn.Linear(2, 2)
        self.semantic_projection = nn.Linear(2, 2)
        self.semantic_progress = 0.0
        self.active_noise = 1.0


class FakeLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.router = FakeRouter()
        self.condition_encoder = nn.Linear(2, 2)


class FakeController(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([FakeLayer(), FakeLayer()])
        self.router_locked = False

    def set_training_progress(self, progress: float) -> None:
        for layer in self.layers:
            layer.router.semantic_progress = 1.0 if progress >= 0.8 else 0.0
            for parameter in layer.router.parameters():
                parameter.requires_grad_(progress < 1.0)
            for parameter in layer.condition_encoder.parameters():
                parameter.requires_grad_(progress < 1.0)

    def set_router_locked(self, locked: bool = True) -> None:
        self.router_locked = locked
        if locked:
            for layer in self.layers:
                for parameter in layer.router.parameters():
                    parameter.requires_grad_(False)
                for parameter in layer.condition_encoder.parameters():
                    parameter.requires_grad_(False)


class FakeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.moe_controller = FakeController()
        self._w24_v4_training_audit = _new_audit_state()


def phase(*, router: bool, top_decoder: bool, micro_batch_size: int = 4) -> dict:
    roles = ["bridge"]
    if router:
        roles.append("router")
    if top_decoder:
        roles.append("top_decoder")
    return {
        "name": "candidate",
        "train_roles": roles,
        "micro_batch_size": micro_batch_size,
        "semantic_training_progress": 0.8 if router else 1.0,
    }


def test_router_phase_enables_full_semantics_and_trainable_router() -> None:
    model = FakeModel()

    audit = apply_semantic_phase_contract(
        model, phase(router=True, top_decoder=False)
    )

    assert audit["semantic_progress_min"] == 1.0
    assert audit["router_locked"] is False
    assert audit["active_router_parameter_count"] > 0
    assert all(layer.router.active_noise == 0.0 for layer in model.moe_controller.layers)


def test_top_decoder_phase_freezes_router_but_keeps_semantics_active() -> None:
    model = FakeModel()

    audit = apply_semantic_phase_contract(
        model, phase(router=False, top_decoder=True, micro_batch_size=1)
    )

    assert audit["semantic_progress_min"] == 1.0
    assert audit["router_locked"] is True
    assert audit["active_router_parameter_count"] == 0


def test_router_phase_rejects_microbatch_one_and_joint_top_decoder() -> None:
    with pytest.raises(ValueError, match="task-MI-capable"):
        validate_semantic_phase(
            phase(router=True, top_decoder=False, micro_batch_size=1)
        )
    with pytest.raises(ValueError, match="disjoint"):
        validate_semantic_phase(phase(router=True, top_decoder=True))


def test_training_audit_records_task_mi_eligibility_and_loss_windows() -> None:
    model = FakeModel()
    apply_semantic_phase_contract(model, phase(router=True, top_decoder=False))
    batch = SimpleNamespace(
        stage2=SimpleNamespace(
            task_ids=torch.tensor([0, 1, 1, 2]),
            task_mask=torch.tensor([True, True, True, True]),
        )
    )
    output = {
        "loss": torch.tensor(1.0),
        "language_loss": torch.tensor(0.8),
        "stage2_loss": torch.tensor(0.2),
        "moe_loss": torch.tensor(0.1),
    }

    for _ in range(101):
        record_training_forward(model, batch, output)
    report = summarize_training_audit(model._w24_v4_training_audit)
    observed = report["phases"]["candidate"]

    assert observed["microbatch_count"] == 101
    assert observed["task_mi_eligible_rate"] == 1.0
    assert observed["nonzero_moe_rate"] == 1.0
    assert len(observed["loss_windows"]) == 2
    assert observed["first_loss_window"]["language_loss"] == pytest.approx(0.8)


def test_semantic_checks_require_registered_nonzero_moe_rate() -> None:
    protocol = {
        "evaluation": {
            "routing_gates": {
                "minimum_development_task_expert_mutual_information": 0.001
            }
        },
        "training": {
            "semantic_audit_gates": {
                "minimum_router_task_mi_eligible_rate": 0.5,
                "minimum_router_nonzero_moe_rate": 1.0,
            },
            "phases": [
                {"name": "router", "train_roles": ["router"]},
                {"name": "decoder", "train_roles": ["top_decoder"]},
            ],
        }
    }
    result = {
        "mode": "smoke",
        "reports": [
            {
                "phase": "router",
                "phase_audit": {
                    "semantic_contract": {"active_router_parameter_count": 2}
                },
            },
            {
                "phase": "decoder",
                "phase_audit": {"semantic_contract": {"router_locked": True}},
            },
        ]
    }
    audit = {
        "phases": {
            "router": {
                "semantic_progress_min": 1.0,
                "semantic_progress_max": 1.0,
                "task_mi_eligible_rate": 1.0,
                "finite_moe_rate": 1.0,
                "nonzero_moe_rate": 0.5,
            },
            "decoder": {
                "semantic_progress_min": 1.0,
                "semantic_progress_max": 1.0,
            },
        }
    }
    previous = v4._LAST_MODEL
    v4._LAST_MODEL = SimpleNamespace(_w24_v4_evaluation_semantic_progress=[1.0])
    try:
        checks = semantic_checks(result, protocol, audit)
    finally:
        v4._LAST_MODEL = previous

    assert checks["router_phase_moe_auxiliary_nonzero"] is False

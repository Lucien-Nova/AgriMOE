from __future__ import annotations

import pytest
import torch
from torch import nn

from scripts.train_uft_r2s_w24_progressive_unfreeze_v2 import (
    build_schedule,
    cumulative_state_policy,
    group_gradient_norms,
    optimizer_steps,
    validate_resume_lineage,
)


def phase(name: str, roles: list[str], top_count: int = 0) -> dict[str, object]:
    return {
        "name": name,
        "epochs": 1,
        "epoch_size": 32,
        "micro_batch_size": 4,
        "accumulation_steps": 2,
        "checkpoint_interval": 3,
        "smoke_micro_batch_size": 1,
        "smoke_accumulation_steps": 1,
        "smoke_checkpoint_interval": 1,
        "train_roles": roles,
        "top_decoder_layer_count": top_count,
        "learning_rates": {role: 1e-5 for role in roles},
    }


def protocol() -> dict[str, object]:
    return {
        "training": {
            "phases": [
                phase("warmup", ["bridge", "residual"]),
                phase(
                    "expert",
                    ["bridge", "residual", "lora", "expert_adapter"],
                ),
                phase(
                    "top",
                    [
                        "bridge",
                        "residual",
                        "lora",
                        "expert_adapter",
                        "router",
                        "top_decoder",
                    ],
                    4,
                ),
            ]
        }
    }


def test_schedule_uses_phase_specific_batches_and_smoke_steps() -> None:
    development = build_schedule(protocol(), "development")
    smoke = build_schedule(protocol(), "smoke")
    assert [item["optimizer_steps"] for item in development] == [4, 4, 4]
    assert [item["optimizer_steps"] for item in smoke] == [1, 1, 1]
    assert [item["checkpoint_interval"] for item in development] == [3, 3, 3]
    assert optimizer_steps(33, 4, 2) == 5


def test_cumulative_state_policy_survives_phase_resume() -> None:
    schedule = build_schedule(protocol(), "development")
    roles, top_count = cumulative_state_policy(schedule, 1)
    assert roles == {"bridge", "residual", "lora", "expert_adapter"}
    assert top_count == 0
    roles, top_count = cumulative_state_policy(schedule, 2)
    assert "router" in roles and "top_decoder" in roles
    assert top_count == 4


def test_group_gradient_norms_reports_active_and_inactive_groups() -> None:
    active = nn.Parameter(torch.tensor([2.0]))
    inactive = nn.Parameter(torch.tensor([3.0]))
    (active.square().sum()).backward()
    report = group_gradient_norms(
        [
            {"name": "active", "params": [active]},
            {"name": "inactive", "params": [inactive]},
        ]
    )
    assert report["active"] == pytest.approx(4.0)
    assert report["inactive"] == 0.0


def test_resume_lineage_rejects_protocol_drift() -> None:
    audit = {
        "protocol": {"sha256": "protocol"},
        "parents": {"parent": {"sha256": "parent"}},
        "training_inputs": {"cache": {"sha256": "cache"}},
    }
    state = {
        "identity": {
            "protocol_sha256": "protocol",
            "parent_sha256": {"parent": "parent"},
            "training_input_sha256": {"cache": "cache"},
            "mode": "smoke",
        },
        "next_schedule_index": 1,
    }
    validate_resume_lineage(state, audit, "smoke", 3)
    state["identity"]["protocol_sha256"] = "changed"
    with pytest.raises(ValueError, match="protocol_sha256"):
        validate_resume_lineage(state, audit, "smoke", 3)

from __future__ import annotations

import pytest
import torch
from torch import nn

from agrimoe.models.moe import (
    AgriculturalBridgeMoE,
    AgriculturalBridgeMoEConfig,
    IdentityCenteredAgriculturalBridgeMoE,
)
from scripts.train_qwen25_vl7b_rgb_pilot import trainable_state
from scripts.train_qwen25_vl7b_rgb_warmstart_screen import (
    ARM_SPECS,
    dense_parent_source_name,
    expert_differentiation_audit,
    migrate_dense_parent_state,
    parameter_role,
    routing_specialization_audit,
)


def config(
    *, num_experts: int, top_k: int, answer_mode_gate: bool
) -> AgriculturalBridgeMoEConfig:
    return AgriculturalBridgeMoEConfig(
        hidden_size=12,
        agricultural_dim=6,
        bridge_dim=8,
        condition_dim=5,
        num_answer_modes=3,
        num_experts=num_experts,
        top_k=top_k,
        expert_rank=3,
        num_attention_heads=2,
        use_answer_mode_gate=answer_mode_gate,
    )


def inputs(*, dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(17)
    return (
        torch.randn(2, 4, 12, dtype=dtype),
        torch.tensor([[True, True, True, False], [True, True, True, True]]),
        torch.randn(2, 3, 6),
        torch.tensor([[True, True, False], [True, True, True]]),
        torch.randn(2, 5),
        torch.tensor([0, 2], dtype=torch.long),
    )


class BridgeHolder(nn.Module):
    def __init__(self, bridge: nn.Module) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.bridge = bridge


def freeze_dense_only_parameters(bridge: AgriculturalBridgeMoE) -> None:
    bridge.answer_mode_gate_logits.requires_grad_(False)
    bridge.answer_mode_embedding.requires_grad_(False)
    bridge.condition_norm.requires_grad_(False)
    bridge.router.requires_grad_(False)


def test_warmstart_arms_isolate_sparse_and_gate_factors() -> None:
    assert ARM_SPECS == {
        "b0_dense_continue": {
            "num_experts": 1,
            "top_k": 1,
            "answer_mode_gate": "disabled",
        },
        "b1_warm_moe": {
            "num_experts": 4,
            "top_k": 2,
            "answer_mode_gate": "disabled",
        },
        "b2_warm_moe_gate": {
            "num_experts": 4,
            "top_k": 2,
            "answer_mode_gate": "identity_centered_fp32",
        },
    }


def test_dense_parent_source_maps_every_sparse_expert_to_expert_zero() -> None:
    name = "language.model.visual.merger.bridge.experts.3.adapter.1.weight"

    assert dense_parent_source_name(name) == (
        "language.model.visual.merger.bridge.experts.0.adapter.1.weight"
    )
    assert dense_parent_source_name("stage2_model.query.weight") == (
        "stage2_model.query.weight"
    )


def test_dense_expert_replication_preserves_initial_bridge_function() -> None:
    torch.manual_seed(23)
    dense = AgriculturalBridgeMoE(
        config(num_experts=1, top_k=1, answer_mode_gate=False)
    )
    freeze_dense_only_parameters(dense)
    with torch.no_grad():
        dense.output_projection.weight.normal_(std=0.02)
    parent = BridgeHolder(dense)
    parent_state = trainable_state(parent)

    torch.manual_seed(29)
    sparse = IdentityCenteredAgriculturalBridgeMoE(
        config(num_experts=4, top_k=2, answer_mode_gate=True)
    )
    target = BridgeHolder(sparse)
    audit = migrate_dense_parent_state(
        target, parent_state, arm="b2_warm_moe_gate"
    )

    dense_output, _ = dense(*inputs())
    sparse_output, sparse_diagnostics = sparse(*inputs())

    assert audit["all_parent_tensors_consumed"] is True
    assert audit["expert_clones_exact"] is True
    assert audit["replicated_expert_tensor_count"] == 12
    assert audit["fresh_tensor_count"] == 8
    assert torch.allclose(sparse_output, dense_output, atol=1e-6, rtol=1e-6)
    assert sparse_diagnostics.answer_mode_gates.tolist() == [1.0, 1.0]


def test_identity_centered_gate_retains_fp32_after_bfloat16_bridge() -> None:
    bridge = IdentityCenteredAgriculturalBridgeMoE(
        config(num_experts=4, top_k=2, answer_mode_gate=True)
    ).to(torch.bfloat16)
    bridge.promote_answer_mode_gate_to_float32()
    with torch.no_grad():
        bridge.output_projection.weight.normal_(std=0.02)
        bridge.answer_mode_gate_logits[0] = 0.01
        bridge.answer_mode_gate_logits[2] = -0.01

    enhanced, diagnostics = bridge(*inputs(dtype=torch.bfloat16))
    enhanced.float().square().mean().backward()

    assert bridge.answer_mode_gate_logits.dtype == torch.float32
    assert enhanced.dtype == torch.bfloat16
    assert diagnostics.answer_mode_gates.dtype == torch.float32
    assert diagnostics.answer_mode_gates.tolist() == pytest.approx(
        [1.004999995, 0.995000005], rel=1e-5
    )
    assert bridge.answer_mode_gate_logits.grad is not None
    assert torch.count_nonzero(bridge.answer_mode_gate_logits.grad).item() == 2


def test_routing_specialization_permutation_audit_detects_task_structure() -> None:
    specialized = []
    independent = []
    for index in range(80):
        task_id = index % 2
        specialized.append(
            {
                "task_id": task_id,
                "routing": {
                    "probabilities": [1.0, 0.0]
                    if task_id == 0
                    else [0.0, 1.0]
                },
            }
        )
        independent.append(
            {"task_id": task_id, "routing": {"probabilities": [0.5, 0.5]}}
        )

    observed = routing_specialization_audit(
        specialized, num_experts=2, seed=31, permutations=100
    )
    null = routing_specialization_audit(
        independent, num_experts=2, seed=31, permutations=100
    )

    assert observed["normalized_mutual_information"] == pytest.approx(1.0)
    assert observed["permutation_p_value"] == pytest.approx(1 / 101)
    assert observed["observed_mutual_information"] > observed["null_95th_percentile"]
    assert null["observed_mutual_information"] == pytest.approx(0.0)
    assert null["permutation_p_value"] == pytest.approx(1.0)


def test_expert_differentiation_is_zero_for_clones_and_positive_after_change() -> None:
    bridge = AgriculturalBridgeMoE(
        config(num_experts=4, top_k=2, answer_mode_gate=False)
    )
    with torch.no_grad():
        source = bridge.experts[0].state_dict()
        for expert in bridge.experts[1:]:
            expert.load_state_dict(source)
    cloned = expert_differentiation_audit(bridge)
    with torch.no_grad():
        next(bridge.experts[3].parameters()).add_(0.1)
    differentiated = expert_differentiation_audit(bridge)

    assert cloned["maximum_pairwise_relative_l2"] == pytest.approx(0.0)
    assert differentiated["maximum_pairwise_relative_l2"] > 0.0
    assert differentiated["pair_count"] == 6


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (
            "language.model.visual.merger.bridge.answer_mode_gate_logits",
            "gate",
        ),
        ("language.layer.q_proj.lora_A.default.weight", "lora"),
        ("stage2_model.query_model.weight", "query"),
        ("language.model.visual.merger.bridge.router.1.weight", "bridge"),
    ],
)
def test_warmstart_parameter_roles_are_disjoint(
    name: str, expected: str
) -> None:
    assert parameter_role(name) == expected

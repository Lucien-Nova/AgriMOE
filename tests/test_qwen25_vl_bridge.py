from __future__ import annotations

import pytest
import torch
from torch import nn

from agrimoe.models.moe.qwen25_vl_bridge import (
    AgriculturalBridgeContext,
    AgriculturalBridgeMoE,
    AgriculturalBridgeMoEConfig,
    Qwen25VLPatchMergerBridge,
    agricultural_bridge_context_from_stage2,
    install_qwen25_vl_patch_merger_bridge,
    qwen25_vl_merged_token_sample_ids,
    qwen25_vl_visual_module,
)


def fixture_config() -> AgriculturalBridgeMoEConfig:
    return AgriculturalBridgeMoEConfig(
        hidden_size=12,
        agricultural_dim=6,
        bridge_dim=8,
        condition_dim=5,
        num_answer_modes=3,
        num_experts=4,
        top_k=2,
        expert_rank=3,
        num_attention_heads=2,
    )


def fixture_inputs() -> tuple[torch.Tensor, ...]:
    torch.manual_seed(7)
    return (
        torch.randn(2, 4, 12),
        torch.tensor([[True, True, True, False], [True, True, True, True]]),
        torch.randn(2, 3, 6),
        torch.tensor([[True, True, False], [True, True, True]]),
        torch.randn(2, 5),
        torch.tensor([0, 2], dtype=torch.long),
    )


def test_zero_initialized_bridge_is_exact_native_identity() -> None:
    bridge = AgriculturalBridgeMoE(fixture_config())
    inputs = fixture_inputs()
    enhanced, diagnostics = bridge(*inputs)

    assert torch.equal(enhanced, inputs[0])
    assert diagnostics.top_indices.shape == (2, 2)
    assert diagnostics.top_weights.sum(dim=1).tolist() == pytest.approx([1.0, 1.0])
    assert diagnostics.expert_load.sum().item() == pytest.approx(1.0)
    assert diagnostics.balance_loss.isfinite()


def test_zero_projection_receives_first_step_gradient() -> None:
    bridge = AgriculturalBridgeMoE(fixture_config())
    enhanced, _ = bridge(*fixture_inputs())
    enhanced.square().mean().backward()

    gradient = bridge.output_projection.weight.grad
    assert gradient is not None
    assert torch.count_nonzero(gradient).item() > 0


def test_nonzero_output_projection_changes_only_valid_tokens() -> None:
    bridge = AgriculturalBridgeMoE(fixture_config())
    with torch.no_grad():
        bridge.output_projection.weight.normal_(std=0.02)
    inputs = fixture_inputs()
    enhanced, _ = bridge(*inputs)

    assert not torch.equal(enhanced[inputs[1]], inputs[0][inputs[1]])
    assert torch.equal(enhanced[~inputs[1]], inputs[0][~inputs[1]])


def test_bfloat16_bridge_accepts_float32_agricultural_context() -> None:
    bridge = AgriculturalBridgeMoE(fixture_config()).to(torch.bfloat16)
    inputs = list(fixture_inputs())
    inputs[0] = inputs[0].to(torch.bfloat16)

    enhanced, diagnostics = bridge(*inputs)

    assert enhanced.dtype == torch.bfloat16
    assert torch.equal(enhanced, inputs[0])
    assert diagnostics.probabilities.dtype == torch.float32


def test_qwen_grid_to_sample_mapping_uses_spatial_merge_area() -> None:
    grid = torch.tensor([[1, 4, 4], [1, 2, 4], [2, 2, 2]])
    image_samples = torch.tensor([0, 1, 1], dtype=torch.long)

    mapping = qwen25_vl_merged_token_sample_ids(grid, image_samples)

    assert mapping.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]


def test_stage2_context_factory_supports_paired_images() -> None:
    projected_queries = torch.randn(2, 5, 6)
    query_mask = torch.tensor(
        [[True, True, True, False, False], [True, True, True, True, True]]
    )
    semantic_condition = torch.randn(2, 5)
    answer_mode_ids = torch.tensor([0, 2], dtype=torch.long)

    context = agricultural_bridge_context_from_stage2(
        {
            "projected_queries": projected_queries,
            "query_mask": query_mask,
        },
        semantic_condition,
        answer_mode_ids,
        image_grid_thw=torch.tensor([[1, 4, 4], [1, 2, 4], [1, 2, 2]]),
        image_sample_ids=torch.tensor([0, 1, 1], dtype=torch.long),
    )

    assert context.agricultural_queries is projected_queries
    assert context.agricultural_mask is query_mask
    assert context.semantic_condition is semantic_condition
    assert context.answer_mode_ids is answer_mode_ids
    assert context.token_sample_ids.tolist() == [0, 0, 0, 0, 1, 1, 1]


def test_stage2_context_factory_rejects_invalid_query_mask() -> None:
    with pytest.raises(ValueError, match="query_mask"):
        agricultural_bridge_context_from_stage2(
            {
                "projected_queries": torch.randn(1, 3, 6),
                "query_mask": torch.ones(1, 3),
            },
            semantic_condition=torch.randn(1, 5),
            answer_mode_ids=torch.zeros(1, dtype=torch.long),
            image_grid_thw=torch.tensor([[1, 2, 2]]),
            image_sample_ids=torch.zeros(1, dtype=torch.long),
        )


def test_patch_merger_wrapper_is_native_without_context() -> None:
    torch.manual_seed(11)
    native_merger = nn.Linear(4, 12, bias=False)
    wrapper = Qwen25VLPatchMergerBridge(
        native_merger, AgriculturalBridgeMoE(fixture_config())
    )
    hidden = torch.randn(7, 4)

    expected = native_merger(hidden)
    observed = wrapper(hidden)

    assert torch.equal(observed, expected)
    assert wrapper.last_diagnostics is None


def test_patch_merger_wrapper_preserves_order_and_identity_with_context() -> None:
    torch.manual_seed(13)
    native_merger = nn.Linear(4, 12, bias=False)
    wrapper = Qwen25VLPatchMergerBridge(
        native_merger, AgriculturalBridgeMoE(fixture_config())
    )
    hidden = torch.randn(7, 4)
    context = AgriculturalBridgeContext(
        token_sample_ids=torch.tensor([0, 0, 1, 1, 1, 0, 1], dtype=torch.long),
        agricultural_queries=torch.randn(2, 3, 6),
        agricultural_mask=torch.tensor([[True, True, False], [True, True, True]]),
        semantic_condition=torch.randn(2, 5),
        answer_mode_ids=torch.tensor([0, 2], dtype=torch.long),
    )

    expected = native_merger(hidden)
    with wrapper.route(context):
        observed = wrapper(hidden)

    assert torch.equal(observed, expected)
    assert wrapper.context is None
    assert wrapper.last_diagnostics is not None


def test_bridge_rejects_invalid_answer_mode() -> None:
    bridge = AgriculturalBridgeMoE(fixture_config())
    inputs = list(fixture_inputs())
    inputs[-1] = torch.tensor([0, 3], dtype=torch.long)

    with pytest.raises(ValueError, match="out-of-range"):
        bridge(*inputs)


def test_disabled_answer_mode_gate_uses_unit_residual_scale() -> None:
    config = fixture_config()
    config = AgriculturalBridgeMoEConfig(
        **{
            **config.__dict__,
            "use_answer_mode_gate": False,
        }
    )
    bridge = AgriculturalBridgeMoE(config)
    with torch.no_grad():
        bridge.output_projection.weight.normal_(std=0.02)

    enhanced, diagnostics = bridge(*fixture_inputs())

    assert not torch.equal(enhanced, fixture_inputs()[0])
    assert diagnostics.answer_mode_gates.tolist() == [1.0, 1.0]


def test_installer_wraps_only_native_visual_merger() -> None:
    merger = nn.Linear(4, 12, bias=False)
    model = nn.Module()
    model.model = nn.Module()
    model.model.visual = nn.Module()
    model.model.visual.merger = merger
    model.config = type(
        "Config", (), {"vision_config": type("Vision", (), {"out_hidden_size": 12})()}
    )()
    bridge = AgriculturalBridgeMoE(fixture_config())

    wrapper = install_qwen25_vl_patch_merger_bridge(model, bridge)

    assert model.model.visual.merger is wrapper
    assert wrapper.native_merger is merger
    with pytest.raises(RuntimeError, match="already installed"):
        install_qwen25_vl_patch_merger_bridge(model, bridge)


def test_visual_module_resolution_supports_peft_style_wrapper() -> None:
    base = nn.Module()
    base.model = nn.Module()
    base.model.visual = nn.Module()
    base.model.visual.merger = nn.Linear(4, 12, bias=False)

    class PeftStyleWrapper(nn.Module):
        def __init__(self, wrapped: nn.Module) -> None:
            super().__init__()
            self.wrapped = wrapped
            self.config = type(
                "Config",
                (),
                {
                    "vision_config": type(
                        "Vision", (), {"out_hidden_size": 12}
                    )()
                },
            )()

        def get_base_model(self) -> nn.Module:
            return self.wrapped

    model = PeftStyleWrapper(base)
    bridge = AgriculturalBridgeMoE(fixture_config())

    wrapper = install_qwen25_vl_patch_merger_bridge(model, bridge)

    assert qwen25_vl_visual_module(model).merger is wrapper

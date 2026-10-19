from dataclasses import replace

import torch
from torch import nn

from agrimoe.models.moe.qwen_revision2 import QwenRevision2MoEController
from agrimoe.models.moe.semantic import SemanticRouterContext
from agrimoe.models.moe.semantic_revision2 import (
    Revision2SemanticMoEConfig,
    Revision2SemanticSparseMoE,
    task_expert_mutual_information_loss,
)


class TinyFFN(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_size * 2, hidden_size, bias=False),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.layers(hidden_states)


class TinyDecoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp = TinyFFN(8)


class TinyQwen(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(TinyDecoderLayer() for _ in range(6))


def make_config(**overrides: object) -> Revision2SemanticMoEConfig:
    values = {
        "hidden_size": 8,
        "num_tasks": 3,
        "num_concepts": 5,
        "num_modalities": 3,
        "condition_dim": 4,
        "num_specialists": 4,
        "top_k": 2,
        "router_noise": 0.0,
        "initialization_noise": 0.0,
        "visual_feature_dim": 6,
        "semantic_start_fraction": 0.5,
        "semantic_ramp_fraction": 0.25,
    }
    values.update(overrides)
    return Revision2SemanticMoEConfig(**values)


def make_context() -> SemanticRouterContext:
    return SemanticRouterContext(
        task_ids=torch.tensor([0, 2]),
        task_mask=torch.ones(2, dtype=torch.bool),
        concept_targets=torch.tensor(
            [[1, 0, 1, 0, 0], [0, 1, 0, 0, 0]], dtype=torch.float32
        ),
        concept_mask=torch.ones(2, 5, dtype=torch.bool),
        modality_ids=torch.zeros(2, 1, dtype=torch.long),
        visual_mask=torch.ones(2, 1, dtype=torch.bool),
        visual_summary=torch.randn(2, 6),
    )


def test_revision2_preserves_dense_function_at_initialization() -> None:
    dense = TinyFFN(8)
    reference = TinyFFN(8)
    reference.load_state_dict(dense.state_dict())
    moe = Revision2SemanticSparseMoE(dense, make_config())
    moe.set_context(make_context())
    hidden_states = torch.randn(2, 4, 8)

    output = moe(hidden_states)

    torch.testing.assert_close(output, reference(hidden_states), atol=1e-6, rtol=1e-6)


def test_revision2_semantics_are_delayed_and_token_router_freezes() -> None:
    controller = QwenRevision2MoEController.install(TinyQwen(), make_config())
    layer = controller.layers[0]

    controller.set_training_progress(0.4)
    assert layer.router.semantic_progress == 0.0
    assert layer.router.token_projection.weight.requires_grad
    controller.set_training_progress(0.625)

    assert layer.router.semantic_progress == 0.5
    assert not layer.router.token_projection.weight.requires_grad
    assert layer.router.task_projection.weight.requires_grad
    assert layer.router.active_noise == 0.0


def test_revision2_visual_summary_changes_routes_after_activation() -> None:
    moe = Revision2SemanticSparseMoE(
        TinyFFN(8),
        make_config(
            use_task_condition=False,
            use_concept_condition=False,
            use_modality_condition=False,
            max_task_scale=0.0,
            max_concept_scale=0.0,
            max_modality_scale=0.0,
            max_visual_scale=1.0,
        ),
    )
    moe.router.set_semantic_progress(1.0)
    with torch.no_grad():
        moe.condition_encoder.visual_projection[1].weight.fill_(0.5)
        moe.router.visual_projection.weight.fill_(0.25)
        moe.router.visual_projection.weight[1].fill_(-0.25)
    hidden = torch.zeros(2, 3, 8)
    context = make_context()
    context.visual_summary[0].fill_(1.0)
    context.visual_summary[1].fill_(-1.0)
    branches = moe.condition_encoder(context)

    _, weights, _ = moe.router(
        hidden, branches, context.modality_ids, context.visual_mask
    )

    assert not torch.equal(weights[0], weights[1])


def test_revision2_zero_concept_scale_is_an_exact_concept_fallback() -> None:
    encoder = Revision2SemanticSparseMoE(TinyFFN(8), make_config()).condition_encoder
    context = make_context()
    scaled_context = replace(context, concept_scale=torch.zeros(2))

    branches = encoder(scaled_context)

    torch.testing.assert_close(branches.concept, torch.zeros_like(branches.concept))


def test_task_mi_loss_prefers_task_separated_routes() -> None:
    tasks = torch.tensor([0, 0, 1, 1])
    mask = torch.ones(4, dtype=torch.bool)
    separated = torch.tensor(
        [
            [[0.99, 0.01]],
            [[0.99, 0.01]],
            [[0.01, 0.99]],
            [[0.01, 0.99]],
        ]
    )
    uniform = torch.full_like(separated, 0.5)

    separated_loss, separated_mi = task_expert_mutual_information_loss(
        separated, tasks, mask, num_tasks=3
    )
    uniform_loss, uniform_mi = task_expert_mutual_information_loss(
        uniform, tasks, mask, num_tasks=3
    )

    assert separated_mi > 0.9
    assert separated_loss < uniform_loss
    assert uniform_mi == 0.0


def test_revision2_auxiliary_loss_backpropagates_to_semantic_branches() -> None:
    moe = Revision2SemanticSparseMoE(TinyFFN(8), make_config())
    moe.router.set_semantic_progress(1.0)
    moe.set_context(make_context())
    output = moe(torch.randn(2, 5, 8))

    (output.square().mean() + moe.auxiliary_loss()).backward()

    assert moe.router.task_projection.weight.grad is not None
    assert moe.router.visual_projection.weight.grad is not None
    assert torch.isfinite(moe.router.task_projection.weight.grad).all()

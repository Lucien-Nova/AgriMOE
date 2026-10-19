import torch
from torch import nn

from agrimoe.models.moe.qwen_revision3 import QwenRevision3MoEController
from agrimoe.models.moe.semantic import SemanticRouterContext
from agrimoe.models.moe.semantic_revision3 import (
    Revision3SemanticMoEConfig,
    Revision3SemanticSparseMoE,
    router_kl_divergence,
)
from agrimoe.trainers.stage3_revision3_nonregression_trainer import (
    sample_nonregression_loss,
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


def make_config(**overrides: object) -> Revision3SemanticMoEConfig:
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
        "max_task_scale": 0.5,
        "max_concept_scale": 0.5,
        "max_modality_scale": 0.0,
        "max_visual_scale": 0.5,
        "semantic_start_fraction": 0.5,
        "semantic_ramp_fraction": 0.25,
        "router_kl_weight": 0.1,
        "task_mi_weight": 0.001,
    }
    values.update(overrides)
    return Revision3SemanticMoEConfig(**values)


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


def test_revision3_initial_student_is_exact_teacher_fallback() -> None:
    moe = Revision3SemanticSparseMoE(TinyFFN(8), make_config())
    context = make_context()
    hidden_states = torch.randn(2, 4, 8)
    moe.set_context(context)

    moe.set_semantic_enabled(False)
    teacher_output = moe(hidden_states)
    teacher_routes = moe.router.last_probabilities.detach().clone()
    moe.set_teacher_probabilities(teacher_routes)
    moe.set_semantic_enabled(True)
    student_output = moe(hidden_states)

    torch.testing.assert_close(student_output, teacher_output, atol=1e-6, rtol=1e-6)
    assert float(moe.last_router_kl) == 0.0
    expected_confidence = torch.sigmoid(torch.tensor(-4.0))
    torch.testing.assert_close(
        moe.condition_encoder.last_confidence.mean(), expected_confidence
    )


def test_revision3_semantic_shift_produces_positive_router_kl() -> None:
    moe = Revision3SemanticSparseMoE(TinyFFN(8), make_config())
    context = make_context()
    hidden_states = torch.randn(2, 4, 8)
    moe.set_context(context)
    moe.set_semantic_enabled(False)
    moe(hidden_states)
    teacher_routes = moe.router.last_probabilities.detach().clone()
    moe.set_teacher_probabilities(teacher_routes)
    with torch.no_grad():
        moe.condition_encoder.confidence_gate.projection[2].bias.fill_(4.0)
        moe.router.task_projection.weight.zero_()
        moe.router.task_projection.weight[0, 0] = 1.0
        moe.router.task_projection.weight[1, 0] = -1.0
    moe.set_semantic_enabled(True)

    moe(hidden_states)

    assert float(moe.last_router_kl) > 0.0


def test_revision3_visual_router_receives_gradient_at_initialization() -> None:
    moe = Revision3SemanticSparseMoE(TinyFFN(8), make_config())
    moe.set_context(make_context())
    moe.set_semantic_enabled(True)

    output = moe(torch.randn(2, 4, 8))
    (output.square().mean() + moe.auxiliary_loss()).backward()

    gradient = moe.router.visual_projection.weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()


def test_revision3_controller_freezes_teacher_and_student_parameter_sets() -> None:
    controller = QwenRevision3MoEController.install(TinyQwen(), make_config())
    controller.configure_teacher_training()
    layer = controller.layers[0]

    assert layer.router.token_projection.weight.requires_grad
    assert layer.specialists[0].adapter[0].weight.requires_grad
    assert not layer.condition_encoder.confidence_gate.projection[0].weight.requires_grad

    controller.configure_student_training()

    assert not layer.router.token_projection.weight.requires_grad
    assert not layer.specialists[0].adapter[0].weight.requires_grad
    assert layer.router.task_projection.weight.requires_grad
    assert layer.condition_encoder.visual_projection[1].weight.requires_grad
    assert layer.condition_encoder.confidence_gate.projection[0].weight.requires_grad


def test_revision3_semantic_parent_state_round_trip_is_exact() -> None:
    first = QwenRevision3MoEController.install(TinyQwen(), make_config())
    state = first.semantic_state_dict()
    second = QwenRevision3MoEController.install(TinyQwen(), make_config())

    second.load_semantic_state_dict(state)

    restored = second.semantic_state_dict()
    assert set(restored) == set(state)
    for name in state:
        torch.testing.assert_close(restored[name], state[name])


def test_revision3_losses_are_one_sided_and_zero_at_teacher() -> None:
    teacher = torch.tensor([1.0, 2.0, 3.0])
    student = torch.tensor([0.5, 2.5, 4.0], requires_grad=True)
    nonregression = sample_nonregression_loss(student, teacher)
    identical_router = torch.full((2, 3, 4), 0.25)

    assert torch.isclose(nonregression, torch.tensor(0.5))
    assert float(router_kl_divergence(identical_router, identical_router)) == 0.0
    nonregression.backward()
    torch.testing.assert_close(student.grad, torch.tensor([0.0, 1 / 3, 1 / 3]))

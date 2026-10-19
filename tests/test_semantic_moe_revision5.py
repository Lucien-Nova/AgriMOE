from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from agrimoe.data import Stage2Batch, VisionLanguageBatch
from agrimoe.models.language.qwen_revision5_bridge import (
    QwenRevision5VisionLanguageBridge,
)
from agrimoe.models.moe.qwen_revision5 import QwenRevision5MoEController
from agrimoe.models.moe.semantic import SemanticRouterContext
from agrimoe.models.moe.semantic_revision5 import (
    Revision5SemanticMoEConfig,
    Revision5SemanticSparseMoE,
)
from agrimoe.trainers.stage3_revision5_spectral_trainer import pure_modality_masks
from agrimoe.trainers.stage3_revision6_causal_trainer import causal_expert_losses


class TinyFFN(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.projection = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.projection(hidden_states)


class TinyDecoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp = TinyFFN(8)


class TinyQwen(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(TinyDecoderLayer() for _ in range(6))


class TinyCausalQwen(TinyQwen):
    """Execute every tiny decoder FFN and return a causal-LM-compatible result."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.output_projection = nn.Linear(8, 7, bias=False)

    def forward(
        self,
        *,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        use_cache: bool,
    ) -> SimpleNamespace:
        del attention_mask, use_cache
        hidden_states = inputs_embeds
        for layer in self.model.layers:
            hidden_states = layer.mlp(hidden_states)
        logits = self.output_projection(hidden_states)
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
        )
        return SimpleNamespace(loss=loss, logits=logits)


class TinyStage2Model(nn.Module):
    """Provide deterministic tensors expected by the language bridge."""

    def forward(self, batch: Stage2Batch) -> dict[str, object]:
        batch_size = batch.visual_tokens.shape[0]
        projected_queries = batch.visual_tokens.new_zeros((batch_size, 4, 8))
        return {
            "predictions": {
                "projected_queries": projected_queries,
                "query_mask": torch.ones(batch_size, 4, dtype=torch.bool),
                "pooled_query": batch.visual_tokens.mean(dim=1),
            },
            "losses": {"total": projected_queries.sum() * 0.0},
        }


class TinyRevision5Bridge(QwenRevision5VisionLanguageBridge):
    """Avoid tokenizer dependencies while exercising the production R5 forward."""

    def __init__(self, language_model: TinyCausalQwen) -> None:
        nn.Module.__init__(self)
        self.stage2_model = TinyStage2Model()
        self.language_model = language_model
        self.visual_to_language = nn.Identity()
        self.auxiliary_weight = 0.2
        self.moe_controller = None
        self.predicted_concept_residual = None
        self.predicted_concept_prefix = None
        self._suppress_visual_prefix = False

    def _language_inputs(
        self,
        visual_queries: torch.Tensor,
        query_mask: torch.Tensor,
        questions: tuple[str, ...],
        answers: tuple[str, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del query_mask, questions, answers
        labels = torch.tensor(
            [[-100, 1, 2, 3], [-100, 2, 3, 4], [-100, 3, 4, 5]],
            device=visual_queries.device,
        )
        attention_mask = torch.ones(labels.shape, dtype=torch.long)
        return visual_queries, attention_mask, labels


def make_config() -> Revision5SemanticMoEConfig:
    return Revision5SemanticMoEConfig(
        hidden_size=8,
        num_tasks=13,
        num_concepts=5,
        num_modalities=3,
        condition_dim=4,
        num_specialists=4,
        top_k=2,
        capacity_factor=2.0,
        router_noise=0.0,
        initialization_noise=0.0,
        balance_weight=0.01,
        z_loss_weight=0.0,
        modality_mi_weight=0.02,
        specialist_adapter_rank=2,
        use_task_condition=True,
        use_concept_condition=True,
        use_modality_condition=True,
        use_visual_condition=True,
        visual_feature_dim=6,
        router_warmup_fraction=0.0,
        router_noise_end_fraction=1.0,
        router_freeze_fraction=1.0,
        max_task_scale=0.5,
        max_concept_scale=0.5,
        max_modality_scale=1.0,
        max_visual_scale=0.5,
        semantic_start_fraction=0.0,
        semantic_ramp_fraction=1.0,
        freeze_token_router_after_semantic_start=False,
        task_mi_weight=0.001,
        confidence_bias=-4.0,
        router_kl_weight=0.0,
        disagreement_coefficient=4.0,
        spectral_expert_index=3,
    )


def make_context() -> SemanticRouterContext:
    return SemanticRouterContext(
        task_ids=torch.tensor([0, 6, 12]),
        task_mask=torch.ones(3, dtype=torch.bool),
        concept_targets=torch.zeros(3, 5),
        concept_mask=torch.ones(3, 5, dtype=torch.bool),
        modality_ids=torch.tensor([[0], [1], [2]]),
        visual_mask=torch.ones(3, 1, dtype=torch.bool),
        visual_summary=torch.randn(3, 6),
    )


def make_stage2_batch() -> Stage2Batch:
    """Construct one RGB/MSI/HSI triplet for bridge-level routing tests."""

    return Stage2Batch(
        visual_tokens=torch.randn(3, 2, 6),
        visual_mask=torch.ones(3, 2, dtype=torch.bool),
        modality_ids=torch.tensor([[0, 0], [1, 1], [2, 2]]),
        task_ids=torch.tensor([0, 6, 12]),
        task_mask=torch.ones(3, dtype=torch.bool),
        task_descriptions=(None, None, None),
        concept_targets=torch.zeros(3, 5),
        concept_mask=torch.ones(3, 5, dtype=torch.bool),
        text_embeddings=None,
        text_mask=torch.zeros(3, dtype=torch.bool),
        sample_ids=("rgb", "msi", "hsi"),
        pair_ids=(None, None, None),
        vocabulary_version="test",
    )


def test_revision5_initial_route_is_exact_r4_parent() -> None:
    moe = Revision5SemanticSparseMoE(TinyFFN(8), make_config())
    moe.set_context(make_context())
    moe.set_semantic_enabled(True)
    hidden = torch.randn(3, 4, 8)
    with torch.no_grad():
        moe.router.modality_projection.weight.zero_()
        moe.router.modality_projection.bias.zero_()
    moe.set_modality_enabled(False)
    parent = moe(hidden)
    parent_routes = moe.router.last_probabilities.clone()
    moe.set_modality_enabled(True)
    student = moe(hidden)

    torch.testing.assert_close(student, parent)
    torch.testing.assert_close(moe.router.last_probabilities, parent_routes)


def test_revision5_parameter_policy_opens_only_modality_branch() -> None:
    controller = QwenRevision5MoEController.install(TinyQwen(), make_config())
    controller.configure_spectral_training()
    trainable = {
        name
        for name, parameter in controller.layers[0].named_parameters()
        if parameter.requires_grad
    }

    assert trainable == {
        "condition_encoder.modality_embedding.weight",
        "condition_encoder.modality_norm.weight",
        "condition_encoder.modality_norm.bias",
        "router.modality_projection.weight",
        "router.modality_projection.bias",
    }


def test_revision5_anchor_and_rgb_route_losses_are_differentiable() -> None:
    controller = QwenRevision5MoEController.install(TinyQwen(), make_config())
    controller.configure_spectral_training()
    layer = controller.layers[0]
    for installed_layer in controller.layers:
        installed_layer.set_context(make_context())
    hidden = torch.randn(3, 4, 8)

    with controller.parent_routing():
        for installed_layer in controller.layers:
            installed_layer(hidden)
    controller.capture_teacher_routes()
    for installed_layer in controller.layers:
        installed_layer(hidden)
    rgb_mask = torch.tensor([True, False, False])
    spectral_mask = ~rgb_mask
    route_kl = controller.rgb_route_distillation_loss(rgb_mask)
    anchor = controller.spectral_anchor_loss(spectral_mask)
    (route_kl + anchor).backward()

    assert float(route_kl) == 0.0
    assert float(anchor) > 0.0
    gradient = layer.router.modality_projection.weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()


def test_revision5_bridge_applies_auxiliary_loss_before_context_cleanup() -> None:
    language_model = TinyCausalQwen()
    bridge = TinyRevision5Bridge(language_model)
    controller = QwenRevision5MoEController.install(language_model, make_config())
    bridge.moe_controller = controller
    controller.configure_spectral_training()
    with torch.no_grad():
        for layer in controller.layers:
            layer.router.modality_projection.weight.normal_(std=0.2)

    output = bridge.forward_with_answer_logits(
        VisionLanguageBatch(
            stage2=make_stage2_batch(),
            questions=("q1", "q2", "q3"),
            answers=("a1", "a2", "a3"),
        )
    )
    assert float(output["moe_loss"]) > 0.0
    assert all(layer.context is None for layer in controller.layers)
    output["moe_loss"].backward()

    gradient = controller.layers[0].router.modality_projection.weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert float(gradient.abs().sum()) > 0.0


def test_revision5_pure_modality_masks_identify_triplet() -> None:
    modality_ids = torch.tensor([[0, 0], [0, -1], [2, 2]])
    visual_mask = torch.tensor([[True, True], [True, False], [True, True]])

    rgb, msi, hsi, spectral = pure_modality_masks(modality_ids, visual_mask)

    assert rgb.tolist() == [True, True, False]
    assert msi.tolist() == [False, False, False]
    assert hsi.tolist() == [False, False, True]
    assert spectral.tolist() == [False, False, True]


def test_revision6_parameter_phases_are_disjoint_and_parent_is_restored() -> None:
    controller = QwenRevision5MoEController.install(TinyQwen(), make_config())
    controller.capture_revision5_parent_state()
    groups = controller.revision6_parameter_groups()
    original_expert = groups["expert"][0].detach().clone()
    original_modality = groups["modality"][0].detach().clone()
    with torch.no_grad():
        groups["expert"][0].add_(1.0)
        groups["modality"][0].add_(1.0)
    changed_expert = groups["expert"][0].detach().clone()
    changed_modality = groups["modality"][0].detach().clone()

    with controller.revision5_parent_parameters():
        torch.testing.assert_close(groups["expert"][0], original_expert)
        torch.testing.assert_close(groups["modality"][0], original_modality)
    torch.testing.assert_close(groups["expert"][0], changed_expert)
    torch.testing.assert_close(groups["modality"][0], changed_modality)

    controller.configure_revision6_expert_binding()
    assert all(parameter.requires_grad for parameter in groups["expert"])
    assert not any(parameter.requires_grad for parameter in groups["modality"])
    controller.configure_revision6_router_calibration()
    assert not any(parameter.requires_grad for parameter in groups["expert"])
    assert all(parameter.requires_grad for parameter in groups["modality"])


def test_revision6_causal_loss_updates_only_spectral_baseline() -> None:
    baseline = torch.tensor([1.0, 1.1, 2.0], requires_grad=True)
    zero_expert = torch.tensor([1.1, 1.2, 1.8])
    rgb_mask = torch.tensor([True, True, False])
    spectral_mask = ~rgb_mask

    causal, specificity, spectral_effect, rgb_effect = causal_expert_losses(
        baseline,
        zero_expert,
        rgb_mask,
        spectral_mask,
        causal_margin=0.05,
        specificity_margin=0.01,
    )
    (causal + specificity).backward()

    assert float(spectral_effect) < 0.0
    assert float(rgb_effect) > 0.0
    assert baseline.grad is not None
    assert baseline.grad[:2].abs().sum() == 0.0
    assert baseline.grad[2] > 0.0

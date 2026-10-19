from types import SimpleNamespace

import torch

from agrimoe.data import ConceptVocabulary, Stage2Batch
from agrimoe.models.fusion import MultimodalProjector
from agrimoe.models.language.local_entity_probe import DualLocalEntityProbe
from agrimoe.models.language.role_gated_hierarchical_entity_probe import (
    RoleGatedConditionalDiseaseResidual,
)
from agrimoe.models.language.unified_role_gated_entity import (
    FrozenRoleGatedEntitySidecar,
    RoleGatedQuestionBatch,
)
from agrimoe.models.moe.entity_conditioned import attach_entity_conditioned_controller
from agrimoe.models.moe.qwen_revision5 import QwenRevision5MoEController


def vocabulary() -> ConceptVocabulary:
    return ConceptVocabulary(
        version="test-v1",
        categories={
            "crop": ("wheat", "rice"),
            "organ": ("leaf",),
            "symptom": (),
            "disease": ("rust", "blight", "healthy"),
            "growth": (),
            "spatial": (),
            "spectral": (),
        },
    )


def test_sidecar_builds_soft_router_entities_and_protects_unsafe_roles() -> None:
    concepts = vocabulary()
    projector = MultimodalProjector(4, 3)
    control = DualLocalEntityProbe(
        3,
        2,
        3,
        crop_pooling="global",
        disease_pooling="global",
        pair_classes=2,
        pair_pooling="fused",
        hidden_dim=8,
        attention_hidden_dim=4,
        attention_heads=2,
        dropout=0.0,
    )
    residual = RoleGatedConditionalDiseaseResidual(
        token_dim=3,
        crop_classes=2,
        disease_classes=3,
        question_task_classes=4,
        hidden_dim=8,
        context_dim=4,
        crop_adapter_rank=2,
        dropout=0.0,
    )
    sidecar = FrozenRoleGatedEntitySidecar(
        projector,
        control,
        residual,
        ((0, 0), (1, 1)),
        concepts,
    )
    questions = RoleGatedQuestionBatch(
        question_task_ids=torch.arange(4),
        disease_role_ids=torch.tensor([0, 1, 2, 3]),
        disease_evidence=torch.tensor([-1, 0, -1, -1]),
    )

    prediction = sidecar(
        torch.randn(4, 5, 4),
        torch.ones(4, 5, dtype=torch.bool),
        torch.zeros(4, 5, dtype=torch.long),
        torch.zeros(4, 5, dtype=torch.long),
        questions,
    )

    assert prediction.crop_logits.shape == (4, 2)
    assert prediction.disease_log_probs.shape == (4, 3)
    assert prediction.concept_targets.shape == (4, concepts.size)
    assert prediction.concept_mask[:, :2].all()
    assert prediction.concept_mask[:, 3:].tolist() == [
        [True, True, True],
        [True, True, True],
        [False, False, False],
        [False, False, False],
    ]
    assert torch.allclose(prediction.concept_targets[:2].sum(dim=1), torch.tensor([2.0, 2.0]))
    assert torch.allclose(prediction.concept_targets[2:].sum(dim=1), torch.tensor([1.0, 1.0]))
    assert torch.count_nonzero(prediction.residual_logits[2:]) == 0
    sidecar.train()
    assert not sidecar.training
    assert not any(parameter.requires_grad for parameter in sidecar.parameters())


def test_entity_controller_override_is_router_only_and_scoped() -> None:
    parent = QwenRevision5MoEController([SimpleNamespace()], (7,))
    bridge = SimpleNamespace(moe_controller=parent)
    controller = attach_entity_conditioned_controller(bridge)
    batch = Stage2Batch(
        visual_tokens=torch.randn(2, 3, 4),
        visual_mask=torch.ones(2, 3, dtype=torch.bool),
        modality_ids=torch.zeros(2, 3, dtype=torch.long),
        task_ids=torch.tensor([0, 1]),
        task_mask=torch.ones(2, dtype=torch.bool),
        task_descriptions=(None, None),
        concept_targets=torch.zeros(2, 6),
        concept_mask=torch.zeros(2, 6, dtype=torch.bool),
        text_embeddings=None,
        text_mask=torch.zeros(2, dtype=torch.bool),
        sample_ids=("a", "b"),
        pair_ids=(None, None),
        vocabulary_version="test-v1",
    )
    predicted = torch.rand(2, 6)
    predicted_mask = torch.ones(2, 6, dtype=torch.bool)

    baseline = controller._context_from_batch(batch)
    with controller.predicted_entity_concepts(predicted, predicted_mask):
        overridden = controller._context_from_batch(batch)
    restored = controller._context_from_batch(batch)

    assert controller.layers[0] is parent.layers[0]
    assert torch.equal(baseline.concept_targets, batch.concept_targets)
    assert torch.equal(overridden.concept_targets, predicted)
    assert torch.equal(overridden.concept_mask, predicted_mask)
    assert torch.equal(restored.concept_targets, batch.concept_targets)

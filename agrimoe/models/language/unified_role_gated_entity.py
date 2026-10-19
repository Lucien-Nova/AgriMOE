"""Frozen W18-D entity sidecar for unified AgriMoE inference."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from agrimoe.data import ConceptVocabulary
from agrimoe.data.plant_expert import PLANT_EXPERT_TASKS, plant_expert_task_name
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.models.fusion import MultimodalProjector

from .local_entity_probe import DualLocalEntityProbe
from .question_entity_resolver import QuestionEntityRoleResolver
from .role_gated_hierarchical_entity_probe import RoleGatedConditionalDiseaseResidual

ROLE_TO_ID = {"absent": 0, "target": 1, "comparison": 2, "ambiguous": 3}


@dataclass(frozen=True)
class RoleGatedQuestionBatch:
    """Question-only metadata required by the frozen D3 residual."""

    question_task_ids: torch.Tensor
    disease_role_ids: torch.Tensor
    disease_evidence: torch.Tensor

    def to(self, device: torch.device | str) -> RoleGatedQuestionBatch:
        return RoleGatedQuestionBatch(
            question_task_ids=self.question_task_ids.to(device),
            disease_role_ids=self.disease_role_ids.to(device),
            disease_evidence=self.disease_evidence.to(device),
        )


@dataclass(frozen=True)
class UnifiedEntityPrediction:
    """Frozen entity distributions and their Router-only concept representation."""

    crop_logits: torch.Tensor
    disease_log_probs: torch.Tensor
    residual_logits: torch.Tensor
    concept_targets: torch.Tensor
    concept_mask: torch.Tensor

    @property
    def crop_ids(self) -> torch.Tensor:
        return self.crop_logits.argmax(dim=-1)

    @property
    def disease_ids(self) -> torch.Tensor:
        return self.disease_log_probs.argmax(dim=-1)


def resolve_role_gated_questions(
    questions: Sequence[str],
    question_categories: Sequence[str],
    vocabulary: ConceptVocabulary,
) -> RoleGatedQuestionBatch:
    """Resolve PlantExpert question roles without reading answers or target labels."""

    if len(questions) != len(question_categories) or not questions:
        raise ValueError("questions and categories must be matching non-empty sequences")
    resolver = QuestionEntityRoleResolver(
        crops=vocabulary.categories["crop"],
        diseases=vocabulary.categories["disease"],
    )
    task_lookup = {task: index for index, task in enumerate(PLANT_EXPERT_TASKS)}
    disease_lookup = {
        disease: index for index, disease in enumerate(vocabulary.categories["disease"])
    }
    task_ids = []
    role_ids = []
    evidence_ids = []
    for question, category in zip(questions, question_categories):
        task_name = plant_expert_task_name(category)
        resolution = resolver.resolve(question, category)
        role = resolution.role_for("disease")
        target_terms = {
            mention.canonical_term
            for mention in resolution.mentions_for("disease")
            if mention.role == "target"
        }
        if len(target_terms) > 1:
            raise ValueError("question resolver emitted several disease targets")
        task_ids.append(task_lookup[task_name])
        role_ids.append(ROLE_TO_ID[role])
        evidence_ids.append(
            disease_lookup[next(iter(target_terms))] if target_terms else -1
        )
    return RoleGatedQuestionBatch(
        question_task_ids=torch.tensor(task_ids, dtype=torch.long),
        disease_role_ids=torch.tensor(role_ids, dtype=torch.long),
        disease_evidence=torch.tensor(evidence_ids, dtype=torch.long),
    )


def pair_marginals(
    pair_logits: torch.Tensor,
    pairs: tuple[tuple[int, int], ...],
    crop_classes: int,
    disease_classes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Marginalize the frozen W17 pair head without importing experiment scripts."""

    crop = pair_logits.new_full((len(pair_logits), crop_classes), -torch.inf)
    disease = pair_logits.new_full((len(pair_logits), disease_classes), -torch.inf)
    for label in range(crop_classes):
        selected = [index for index, pair in enumerate(pairs) if pair[0] == label]
        if selected:
            crop[:, label] = torch.logsumexp(pair_logits[:, selected], dim=1)
    for label in range(disease_classes):
        selected = [index for index, pair in enumerate(pairs) if pair[1] == label]
        if selected:
            disease[:, label] = torch.logsumexp(pair_logits[:, selected], dim=1)
    return crop, disease


class FrozenRoleGatedEntitySidecar(nn.Module):
    """Run the exact V0 Projector, W17 control, and confirmed D3 residual."""

    def __init__(
        self,
        visual_projector: MultimodalProjector,
        control_probe: DualLocalEntityProbe,
        residual_head: RoleGatedConditionalDiseaseResidual,
        pairs: tuple[tuple[int, int], ...],
        vocabulary: ConceptVocabulary,
        *,
        artifact_audit: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if not pairs:
            raise ValueError("entity sidecar requires frozen W17 crop-disease pairs")
        self.visual_projector = visual_projector
        self.control_probe = control_probe
        self.residual_head = residual_head
        self.pairs = pairs
        self.vocabulary = vocabulary
        self.artifact_audit = artifact_audit or {}
        self.crop_slice, self.disease_slice = self._entity_slices(vocabulary)
        self.requires_grad_(False).eval()

    @staticmethod
    def _entity_slices(vocabulary: ConceptVocabulary) -> tuple[slice, slice]:
        offset = 0
        slices = {}
        for name, terms in vocabulary.categories.items():
            slices[name] = slice(offset, offset + len(terms))
            offset += len(terms)
        return slices["crop"], slices["disease"]

    @classmethod
    def from_checkpoints(
        cls,
        *,
        v0_checkpoint: Path,
        v0_sha256: str,
        w17_checkpoint: Path,
        w17_sha256: str,
        d3_checkpoint: Path,
        d3_sha256: str,
        vocabulary: ConceptVocabulary,
    ) -> FrozenRoleGatedEntitySidecar:
        """Load every sidecar tensor strictly and verify its immutable parent chain."""

        artifacts = {
            "v0_checkpoint": (v0_checkpoint, v0_sha256),
            "w17_checkpoint": (w17_checkpoint, w17_sha256),
            "d3_checkpoint": (d3_checkpoint, d3_sha256),
        }
        for name, (path, expected) in artifacts.items():
            if sha256_file(path) != expected:
                raise ValueError(f"{name} SHA-256 differs from the migration protocol")

        v0 = torch.load(v0_checkpoint, map_location="cpu", weights_only=False)
        projector_prefix = "stage2_model.query_model.visual_projector."
        projector_state = {
            name.removeprefix(projector_prefix): value
            for name, value in v0["model_state"].items()
            if name.startswith(projector_prefix)
        }
        projector = MultimodalProjector(256, 128)
        projector.load_state_dict(projector_state, strict=True)

        w17 = torch.load(w17_checkpoint, map_location="cpu", weights_only=False)
        pairs = tuple(tuple(pair) for pair in w17["pairs"])
        control = DualLocalEntityProbe(
            128,
            len(vocabulary.categories["crop"]),
            len(vocabulary.categories["disease"]),
            crop_pooling="global",
            disease_pooling="global",
            pair_classes=len(pairs),
            pair_pooling="fused",
            hidden_dim=256,
            attention_hidden_dim=128,
            attention_heads=4,
            dropout=0.1,
        )
        control.load_state_dict(w17["model_state"], strict=True)

        d3 = torch.load(d3_checkpoint, map_location="cpu", weights_only=False)
        if d3["frozen_parent"]["w17_checkpoint_sha256"] != w17_sha256:
            raise ValueError("D3 checkpoint is not anchored to the requested W17 control")
        residual = RoleGatedConditionalDiseaseResidual(
            token_dim=128,
            crop_classes=len(vocabulary.categories["crop"]),
            disease_classes=len(vocabulary.categories["disease"]),
            question_task_classes=len(PLANT_EXPERT_TASKS),
            hidden_dim=256,
            context_dim=64,
            crop_adapter_rank=16,
            dropout=0.1,
            maximum_residual=1.5,
        )
        residual.load_state_dict(d3["model_state"], strict=True)
        return cls(
            projector,
            control,
            residual,
            pairs,
            vocabulary,
            artifact_audit={
                name: {"path": str(path.resolve()), "sha256": expected}
                for name, (path, expected) in artifacts.items()
            },
        )

    def train(self, mode: bool = True) -> FrozenRoleGatedEntitySidecar:
        # The confirmed sidecar is inference-only even when its parent unified model trains.
        super().train(False)
        return self

    @torch.no_grad()
    def forward(
        self,
        visual_tokens: torch.Tensor,
        visual_mask: torch.Tensor,
        modality_ids: torch.Tensor,
        token_type_ids: torch.Tensor | None,
        questions: RoleGatedQuestionBatch,
    ) -> UnifiedEntityPrediction:
        """Predict entities and construct a soft Router-only concept override."""

        questions = questions.to(visual_tokens.device)
        projected = self.visual_projector(
            visual_tokens.detach(), visual_mask, modality_ids, token_type_ids
        )
        control = self.control_probe(projected, visual_mask)
        pair_logits = control["pair_logits"]
        if pair_logits is None:
            raise RuntimeError("W17 sidecar control lacks its joint pair head")
        joint_crop, joint_disease = pair_marginals(
            pair_logits.float(),
            self.pairs,
            len(self.vocabulary.categories["crop"]),
            len(self.vocabulary.categories["disease"]),
        )
        crop_logits = control["crop_logits"].float() + joint_crop
        disease_logits = control["disease_logits"].float() + joint_disease
        candidate = self.residual_head(
            projected.float(),
            visual_mask,
            questions.question_task_ids,
            questions.disease_role_ids,
            questions.disease_evidence,
            disease_logits,
            crop_logits.softmax(dim=-1),
        )

        batch_size = visual_tokens.shape[0]
        concept_targets = visual_tokens.new_zeros(
            (batch_size, self.vocabulary.size), dtype=torch.float32
        )
        concept_mask = torch.zeros_like(concept_targets, dtype=torch.bool)
        concept_targets[:, self.crop_slice] = crop_logits.softmax(dim=-1)
        concept_mask[:, self.crop_slice] = True
        safe_disease = (
            (questions.disease_role_ids == self.residual_head.ABSENT_ROLE)
            | (questions.disease_role_ids == self.residual_head.TARGET_ROLE)
        )
        concept_targets[:, self.disease_slice] = candidate["disease_log_probs"].exp()
        concept_mask[:, self.disease_slice] = safe_disease[:, None]
        # Comparison and ambiguous questions retain no disease Router condition; their
        # frozen W17 distribution remains available for diagnostics and closed-set scoring.
        concept_targets[:, self.disease_slice] *= safe_disease[:, None]
        return UnifiedEntityPrediction(
            crop_logits=crop_logits,
            disease_log_probs=candidate["disease_log_probs"],
            residual_logits=candidate["residual_logits"],
            concept_targets=concept_targets,
            concept_mask=concept_mask,
        )


__all__ = [
    "FrozenRoleGatedEntitySidecar",
    "RoleGatedQuestionBatch",
    "UnifiedEntityPrediction",
    "resolve_role_gated_questions",
]

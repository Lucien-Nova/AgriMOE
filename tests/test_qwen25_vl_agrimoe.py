from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from agrimoe.data import (
    AgriculturalSemantics,
    ConceptVocabulary,
    MultimodalCollator,
    SemanticCollator,
    UnifiedAgriSample,
)
from agrimoe.models.fusion import VisualTokenBatch
from agrimoe.models.language.answer_mode_router import (
    ANSWER_MODE_NAMES,
    answer_mode_id,
)
from agrimoe.models.language.qwen25_vl_agrimoe import (
    Qwen25VLAgriMoE,
    Qwen25VLAgriMoEBatch,
)
from agrimoe.models.moe import AgriculturalBridgeMoE, AgriculturalBridgeMoEConfig
from agrimoe.models.query_former import (
    DynamicQueryConfig,
    Stage2QueryModel,
    Stage2TrainingModel,
)


class TinyAgriculturalTokenizer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(3, 6, bias=False)

    def forward(self, batch) -> VisualTokenBatch:
        rgb = batch.modalities["rgb"]
        pooled = rgb.mean(dim=(-1, -2))
        first = self.projection(pooled)
        tokens = torch.stack((first, first.tanh()), dim=1)
        batch_size = len(batch.sample_ids)
        return VisualTokenBatch(
            tokens=tokens,
            mask=torch.ones(batch_size, 2, dtype=torch.bool, device=tokens.device),
            modality_ids=torch.zeros(
                batch_size, 2, dtype=torch.long, device=tokens.device
            ),
            token_type_ids=torch.zeros(
                batch_size, 2, dtype=torch.long, device=tokens.device
            ),
            wavelengths=tokens.new_full((batch_size, 2), float("nan")),
        )


class TinyLanguageLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(12, 24), nn.GELU(), nn.Linear(24, 12))


class TinyQwen(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(32, 12)
        self.lm_head = nn.Linear(12, 32, bias=False)
        self.model = nn.Module()
        self.model.visual = nn.Module()
        self.model.visual.merger = nn.Linear(4, 12, bias=False)
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList(
            [TinyLanguageLayer(), TinyLanguageLayer()]
        )
        self.config = SimpleNamespace(
            hidden_size=12,
            vision_config=SimpleNamespace(out_hidden_size=12, spatial_merge_size=2),
        )
        self.raise_after_visual = False

    def get_input_embeddings(self) -> nn.Module:
        return self.embedding

    def forward(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        del image_grid_thw, attention_mask, use_cache
        visual = self.model.visual.merger(pixel_values)
        if self.raise_after_visual:
            raise RuntimeError("intentional language failure")
        hidden = self.embedding(input_ids) + visual.mean(dim=0)[None, None, :]
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return SimpleNamespace(loss=loss, logits=logits)

    def generate(self, **kwargs) -> torch.Tensor:
        kwargs.pop("max_new_tokens", None)
        output = self(**kwargs)
        del output
        input_ids = kwargs["input_ids"]
        return torch.cat((input_ids, input_ids.new_ones((len(input_ids), 1))), dim=1)


def make_model() -> Qwen25VLAgriMoE:
    query_model = Stage2QueryModel(
        visual_dim=6,
        hidden_dim=8,
        output_dim=6,
        num_tasks=2,
        concept_vocabulary_size=3,
        text_embedding_dim=12,
        query_config=DynamicQueryConfig(
            base_queries=2,
            task_queries=1,
            concept_queries=1,
            text_queries=1,
        ),
        num_layers=1,
        num_heads=2,
    )
    query_model.enable_r2s_repair(question_queries=1)
    stage2_model = Stage2TrainingModel(query_model)
    qwen = TinyQwen()
    bridge = AgriculturalBridgeMoE(
        AgriculturalBridgeMoEConfig(
            hidden_size=12,
            agricultural_dim=6,
            bridge_dim=8,
            condition_dim=6,
            num_answer_modes=3,
            num_experts=4,
            top_k=2,
            expert_rank=3,
            num_attention_heads=2,
        )
    )
    return Qwen25VLAgriMoE(
        TinyAgriculturalTokenizer(),
        stage2_model,
        qwen,
        bridge,
        auxiliary_weight=0.2,
        balance_weight=0.01,
    )


def make_batch(
    *,
    paired: bool = False,
    labels: bool = True,
    second_concept: bool = True,
) -> Qwen25VLAgriMoEBatch:
    samples = [
        UnifiedAgriSample(
            sample_id="sample-0",
            rgb=torch.full((3, 4, 4), 0.25),
            pair_id="pair-0",
        ),
        UnifiedAgriSample(
            sample_id="sample-1",
            rgb=torch.full((3, 4, 4), 0.75),
            pair_id="pair-1",
        ),
    ]
    agricultural_images = MultimodalCollator(variable_bands="pad")(samples)
    vocabulary = ConceptVocabulary(
        version="tiny-v1",
        categories={
            "crop": ("crop-a",),
            "organ": ("leaf",),
            "symptom": ("spot",),
            "disease": (),
            "growth": (),
            "spatial": (),
            "spectral": (),
        },
    )
    second = ("spot",) if second_concept else ()
    semantics = SemanticCollator(vocabulary)(
        [
            AgriculturalSemantics(task_id=0, crop=("crop-a",)),
            AgriculturalSemantics(task_id=1, symptom=second),
        ]
    )
    image_sample_ids = (
        torch.tensor([0, 1, 1], dtype=torch.long)
        if paired
        else torch.tensor([0, 1], dtype=torch.long)
    )
    image_grid_thw = torch.tensor(
        [[1, 2, 2]] * len(image_sample_ids), dtype=torch.long
    )
    input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long)
    language_labels = input_ids.clone()
    language_labels[:, :2] = -100
    return Qwen25VLAgriMoEBatch(
        agricultural_images=agricultural_images,
        semantics=semantics,
        qwen_inputs={
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "pixel_values": torch.randn(len(image_sample_ids), 4),
            "image_grid_thw": image_grid_thw,
        },
        question_input_ids=torch.tensor([[9, 10], [11, 12]], dtype=torch.long),
        question_attention_mask=torch.ones(2, 2, dtype=torch.bool),
        image_sample_ids=image_sample_ids,
        answer_mode_ids=torch.tensor([0, 2], dtype=torch.long),
        labels=language_labels if labels else None,
    )


def test_end_to_end_forward_uses_real_query_outputs_and_cleans_context() -> None:
    torch.manual_seed(17)
    model = make_model()
    output = model(make_batch())

    assert output["loss"].isfinite()
    assert output["stage2_output"]["predictions"]["projected_queries"].shape[-1] == 6
    assert output["bridge_diagnostics"].top_indices.shape == (2, 2)
    assert model.patch_merger.context is None
    assert model.query_model.use_concept_conditioning is False

    output["loss"].backward()
    assert model.bridge.output_projection.weight.grad is not None
    assert torch.count_nonzero(model.bridge.output_projection.weight.grad) > 0
    assert model.query_model.text_projection.weight.grad is not None
    assert model.query_model.query_former.learnable_queries.grad is not None


def test_target_concepts_cannot_condition_bridge_queries() -> None:
    torch.manual_seed(19)
    model = make_model().eval()
    first = make_batch(second_concept=True)
    second = make_batch(second_concept=False)

    with torch.no_grad():
        _, first_context = model.prepare_bridge_context(first)
        _, second_context = model.prepare_bridge_context(second)

    assert torch.equal(
        first_context.agricultural_queries,
        second_context.agricultural_queries,
    )
    model.query_model.set_concept_conditioning(True)
    with pytest.raises(RuntimeError, match="must remain disabled"):
        model.prepare_bridge_context(first)


def test_paired_images_share_sample_level_route() -> None:
    model = make_model()
    output = model(make_batch(paired=True))

    assert output["bridge_diagnostics"].probabilities.shape == (2, 4)
    assert model.patch_merger.context is None


def test_route_context_is_cleaned_when_language_forward_fails() -> None:
    model = make_model()
    model.language_model.raise_after_visual = True

    with pytest.raises(RuntimeError, match="intentional language failure"):
        model(make_batch())

    assert model.patch_merger.context is None


def test_installation_does_not_replace_dense_language_ffns() -> None:
    qwen = TinyQwen()
    original_mlps = tuple(
        id(layer.mlp) for layer in qwen.model.language_model.layers
    )
    query_model = Stage2QueryModel(
        visual_dim=6,
        hidden_dim=8,
        output_dim=6,
        num_tasks=2,
        concept_vocabulary_size=3,
        text_embedding_dim=12,
        query_config=DynamicQueryConfig(base_queries=2),
        num_layers=1,
        num_heads=2,
    )
    bridge = AgriculturalBridgeMoE(
        AgriculturalBridgeMoEConfig(
            hidden_size=12,
            agricultural_dim=6,
            bridge_dim=8,
            condition_dim=6,
            num_answer_modes=3,
            expert_rank=3,
            num_attention_heads=2,
        )
    )

    model = Qwen25VLAgriMoE(
        TinyAgriculturalTokenizer(),
        Stage2TrainingModel(query_model),
        qwen,
        bridge,
    )

    assert original_mlps == tuple(
        id(layer.mlp) for layer in qwen.model.language_model.layers
    )
    bridge_state_keys = [
        name for name in model.state_dict() if name.endswith("bridge.output_projection.weight")
    ]
    assert bridge_state_keys == [
        "language_model.model.visual.merger.bridge.output_projection.weight"
    ]


def test_answer_mode_ids_are_stable_and_cover_bridge_modes() -> None:
    assert ANSWER_MODE_NAMES == (
        "choice",
        "multi_choice",
        "bbox",
        "numeric",
        "numeric_range",
        "short",
        "generation",
    )
    assert [answer_mode_id(name) for name in ANSWER_MODE_NAMES] == list(range(7))


def test_generation_rejects_labels_and_returns_routing_diagnostics() -> None:
    model = make_model().eval()
    with pytest.raises(ValueError, match="label-free"):
        model.generate(make_batch(labels=True), max_new_tokens=1)

    result = model.generate(make_batch(labels=False), max_new_tokens=1)

    assert result["sequences"].shape == (2, 5)
    assert result["bridge_diagnostics"].top_indices.shape == (2, 2)
    assert model.patch_merger.context is None

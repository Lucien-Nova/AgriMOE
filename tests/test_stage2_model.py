import torch

from agrimoe.models.query_former import (
    DynamicQueryConfig,
    Stage2QueryModel,
    visual_anchor_alignment_loss,
)


def test_stage2_model_dynamic_forward_attention_and_gradients() -> None:
    model = Stage2QueryModel(
        visual_dim=24,
        hidden_dim=32,
        output_dim=48,
        num_tasks=4,
        concept_vocabulary_size=10,
        text_embedding_dim=20,
        query_config=DynamicQueryConfig(
            base_queries=4,
            task_queries=2,
            concept_queries=3,
            text_queries=1,
        ),
        num_layers=2,
        num_heads=4,
    )
    visual_tokens = torch.randn(3, 12, 24, requires_grad=True)
    visual_mask = torch.ones(3, 12, dtype=torch.bool)
    visual_mask[:, -2:] = False
    modality_ids = torch.zeros(3, 12, dtype=torch.long)
    modality_ids[:, 4:8] = 1
    modality_ids[:, 8:] = 2
    concepts = torch.zeros(3, 10)
    concepts[:, :2] = 1

    output = model(
        visual_tokens,
        visual_mask,
        torch.tensor([0, 1, 2]),
        torch.ones(3, dtype=torch.bool),
        concepts,
        torch.ones(3, 10, dtype=torch.bool),
        modality_ids=modality_ids,
        text_embeddings=torch.randn(3, 20),
        text_mask=torch.tensor([True, False, True]),
        return_attention=True,
    )
    assert output["query_tokens"].shape == (3, 10, 32)
    assert output["projected_queries"].shape == (3, 10, 48)
    assert output["query_mask"][:, -1].tolist() == [True, False, True]
    assert len(output["attention_maps"]) == 2
    assert output["task_logits"].shape == (3, 4)
    assert output["concept_logits"].shape == (3, 10)

    output["task_logits"].sum().backward()
    assert torch.isfinite(visual_tokens.grad).all()


def test_stage2_fixed_query_ablation_uses_only_base_queries() -> None:
    model = Stage2QueryModel(
        visual_dim=16,
        hidden_dim=16,
        output_dim=16,
        num_tasks=2,
        concept_vocabulary_size=5,
        text_embedding_dim=8,
        query_config=DynamicQueryConfig(
            base_queries=4,
            task_queries=0,
            concept_queries=0,
            text_queries=0,
            use_task=False,
            use_concept=False,
            use_text=False,
        ),
        num_layers=1,
        num_heads=4,
    )
    output = model(
        torch.randn(2, 6, 16),
        torch.ones(2, 6, dtype=torch.bool),
        torch.tensor([-1, -1]),
        torch.zeros(2, dtype=torch.bool),
        torch.zeros(2, 5),
        torch.zeros(2, 5, dtype=torch.bool),
    )
    assert output["query_tokens"].shape == (2, 4, 16)
    assert output["query_type_mask"].count_nonzero() == 0


def test_r2s_repair_appends_question_queries_and_zero_gated_visual_anchor() -> None:
    model = Stage2QueryModel(
        visual_dim=16,
        hidden_dim=16,
        output_dim=24,
        num_tasks=2,
        concept_vocabulary_size=5,
        text_embedding_dim=8,
        query_config=DynamicQueryConfig(
            base_queries=4,
            task_queries=0,
            concept_queries=0,
            text_queries=0,
            use_task=False,
            use_concept=False,
            use_text=False,
        ),
        num_layers=1,
        num_heads=4,
    )
    model.enable_r2s_repair(question_queries=2)
    output = model(
        torch.randn(2, 6, 16),
        torch.ones(2, 6, dtype=torch.bool),
        torch.tensor([-1, -1]),
        torch.zeros(2, dtype=torch.bool),
        torch.zeros(2, 5),
        torch.zeros(2, 5, dtype=torch.bool),
        text_embeddings=torch.randn(2, 8),
        text_mask=torch.tensor([True, False]),
    )
    assert output["query_tokens"].shape == (2, 6, 16)
    assert output["projected_queries"].shape == (2, 6, 24)
    assert output["query_mask"][0].tolist() == [True] * 6
    assert output["query_mask"][1].tolist() == [True] * 4 + [False] * 2
    assert output["query_type_mask"][:, -2:].tolist() == [[3, 3], [3, 3]]
    assert output["visual_anchor"].shape == (2, 16)


def test_visual_anchor_alignment_loss_backpropagates_to_query_and_anchor() -> None:
    pooled_query = torch.randn(3, 8, requires_grad=True)
    visual_anchor = torch.randn(3, 8, requires_grad=True)
    loss = visual_anchor_alignment_loss(
        pooled_query,
        visual_anchor,
        ("pair-a", "pair-b", "pair-c"),
    )
    loss.backward()
    assert loss.item() > 0
    assert torch.isfinite(pooled_query.grad).all()
    assert torch.isfinite(visual_anchor.grad).all()


def test_concept_conditioning_can_be_disabled_without_disabling_supervision() -> None:
    model = Stage2QueryModel(
        visual_dim=16,
        hidden_dim=16,
        output_dim=16,
        num_tasks=2,
        concept_vocabulary_size=5,
        text_embedding_dim=8,
        query_config=DynamicQueryConfig(
            base_queries=4,
            task_queries=1,
            concept_queries=2,
            text_queries=0,
            use_text=False,
        ),
        num_layers=1,
        num_heads=4,
    )
    model.eval()
    model.set_concept_conditioning(False)
    arguments = {
        "visual_tokens": torch.randn(2, 6, 16),
        "visual_mask": torch.ones(2, 6, dtype=torch.bool),
        "task_ids": torch.tensor([0, 1]),
        "task_mask": torch.ones(2, dtype=torch.bool),
        "concept_mask": torch.ones(2, 5, dtype=torch.bool),
    }
    first = model(concept_targets=torch.eye(5)[:2], **arguments)
    second = model(concept_targets=torch.eye(5)[2:4], **arguments)
    assert first["query_tokens"].shape == (2, 5, 16)
    assert torch.equal(first["query_type_mask"], second["query_type_mask"])
    assert torch.allclose(first["query_tokens"], second["query_tokens"])
    assert first["concept_logits"].shape == (2, 5)


def test_visual_concept_residual_is_parent_equivalent_then_learns_from_visuals() -> None:
    model = Stage2QueryModel(
        visual_dim=16,
        hidden_dim=16,
        output_dim=16,
        num_tasks=2,
        concept_vocabulary_size=5,
        text_embedding_dim=8,
        query_config=DynamicQueryConfig(
            base_queries=4,
            task_queries=0,
            concept_queries=0,
            text_queries=0,
            use_task=False,
            use_concept=False,
            use_text=False,
        ),
        num_layers=1,
        num_heads=4,
    )
    model.enable_r2s_repair(question_queries=2)
    model.set_concept_conditioning(False)
    model.eval()
    arguments = {
        "visual_tokens": torch.randn(2, 6, 16),
        "visual_mask": torch.ones(2, 6, dtype=torch.bool),
        "task_ids": torch.tensor([0, 1]),
        "task_mask": torch.ones(2, dtype=torch.bool),
        "concept_targets": torch.eye(5)[:2],
        "concept_mask": torch.ones(2, 5, dtype=torch.bool),
        "text_embeddings": torch.randn(2, 8),
        "text_mask": torch.ones(2, dtype=torch.bool),
    }
    parent = model(**arguments)
    model.enable_visual_concept_residual()
    repaired = model(**arguments)
    assert torch.equal(repaired["concept_logits"], parent["concept_logits"])
    assert torch.count_nonzero(repaired["visual_concept_residual_logits"]) == 0

    repaired["concept_logits"].sum().backward()
    classifier = model.r2s_visual_concept_residual.classifier
    assert classifier.weight.grad is not None
    assert torch.isfinite(classifier.weight.grad).all()
    assert classifier.weight.grad.abs().sum() > 0

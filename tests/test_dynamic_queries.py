import torch

from agrimoe.models.query_former import (
    AgriculturalConceptBank,
    DynamicQueryConfig,
    DynamicQueryGenerator,
    TaskSemanticEncoder,
)


def test_task_and_concept_encoders_preserve_missing_masks() -> None:
    task_encoder = TaskSemanticEncoder(num_tasks=4, hidden_dim=16, text_embedding_dim=12)
    task_embedding, task_available = task_encoder(
        torch.tensor([1, -1, 2]),
        torch.tensor([True, False, True]),
        torch.randn(3, 12),
        torch.tensor([False, True, True]),
    )
    assert task_embedding.shape == (3, 16)
    assert task_available.tolist() == [True, True, True]

    concept_bank = AgriculturalConceptBank(vocabulary_size=6, hidden_dim=16)
    targets = torch.tensor([[1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]]).float()
    concept_embedding, concept_available = concept_bank(
        targets,
        torch.tensor([[True] * 6, [False] * 6]),
    )
    assert concept_embedding.shape == (2, 16)
    assert concept_available.tolist() == [True, False]


def test_dynamic_query_counts_types_masks_and_config_ablation() -> None:
    config = DynamicQueryConfig(
        base_queries=3,
        task_queries=2,
        concept_queries=2,
        text_queries=1,
        use_concept=False,
    )
    generator = DynamicQueryGenerator(8, config)
    output = generator(
        torch.randn(3, 8),
        task_embedding=torch.randn(2, 8),
        task_mask=torch.tensor([True, False]),
        text_embedding=torch.randn(2, 8),
        text_mask=torch.tensor([True, True]),
    )
    assert output["dynamic_queries"].shape == (2, 6, 8)
    assert output["query_type_mask"][0].tolist() == [0, 0, 0, 1, 1, 3]
    assert output["query_valid_mask"].tolist() == [
        [True, True, True, True, True, True],
        [True, True, True, False, False, True],
    ]


def test_shuffling_task_condition_changes_only_task_query_segment() -> None:
    config = DynamicQueryConfig(
        base_queries=2,
        task_queries=2,
        concept_queries=1,
        text_queries=1,
    )
    generator = DynamicQueryGenerator(8, config)
    base = torch.randn(2, 8)
    task = torch.randn(3, 8)
    concept = torch.randn(3, 8)
    text = torch.randn(3, 8)
    masks = torch.ones(3, dtype=torch.bool)

    original = generator(
        base,
        task_embedding=task,
        task_mask=masks,
        concept_embedding=concept,
        concept_mask=masks,
        text_embedding=text,
        text_mask=masks,
    )["dynamic_queries"]
    shuffled = generator(
        base,
        task_embedding=task.roll(1, 0),
        task_mask=masks,
        concept_embedding=concept,
        concept_mask=masks,
        text_embedding=text,
        text_mask=masks,
    )["dynamic_queries"]

    assert torch.equal(original[:, :2], shuffled[:, :2])
    assert not torch.equal(original[:, 2:4], shuffled[:, 2:4])
    assert torch.equal(original[:, 4:], shuffled[:, 4:])


def test_fused_text_condition_preserves_query_count_and_changes_base_queries() -> None:
    config = DynamicQueryConfig(
        base_queries=4,
        task_queries=2,
        concept_queries=2,
        text_queries=0,
        fuse_text_into_base=True,
    )
    generator = DynamicQueryGenerator(8, config)
    base = torch.randn(4, 8)
    masks = torch.ones(3, dtype=torch.bool)
    arguments = {
        "task_embedding": torch.randn(3, 8),
        "task_mask": masks,
        "concept_embedding": torch.randn(3, 8),
        "concept_mask": masks,
        "text_embedding": torch.randn(3, 8),
        "text_mask": masks,
    }

    original = generator(base, **arguments)
    arguments["text_embedding"] = arguments["text_embedding"].roll(1, 0)
    shuffled = generator(base, **arguments)

    assert original["dynamic_queries"].shape == (3, 8, 8)
    assert original["query_type_mask"][0].tolist() == [0, 0, 0, 0, 1, 1, 2, 2]
    assert not torch.equal(
        original["dynamic_queries"][:, :4], shuffled["dynamic_queries"][:, :4]
    )
    assert torch.equal(
        original["dynamic_queries"][:, 4:], shuffled["dynamic_queries"][:, 4:]
    )


def test_fused_text_condition_rejects_dedicated_text_slots() -> None:
    try:
        DynamicQueryConfig(text_queries=2, fuse_text_into_base=True)
    except ValueError as error:
        assert "cannot also allocate text query slots" in str(error)
    else:
        raise AssertionError("invalid fused-text configuration was accepted")

"""CPU-only tests for the bounded Train-fit multi-step smoke contract."""

from copy import deepcopy

import pytest
import torch

from agrimoe.models.query_former.dynamic import DynamicQueryConfig, DynamicQueryGenerator
from scripts.smoke_track_b_label_free_multistep_gpu5 import select_fit_rows, trainable_parameters


def _rows():
    return [
        {
            "sample_id": f"{category}-{index}",
            "split": "train",
            "source_category": f"category-{category}",
            "image_sha256": f"{category * 10 + index:064x}",
            "answer": "private-value",
        }
        for category in range(9)
        for index in range(4)
    ]


def test_selection_is_answer_independent_and_category_balanced():
    rows = _rows()
    selected = select_fit_rows(rows, 32)
    altered = deepcopy(rows)
    for row in altered:
        row["answer"] = "changed"
    assert [r["sample_id"] for r in selected] == [
        r["sample_id"] for r in select_fit_rows(altered, 32)
    ]
    counts = {
        category: sum(r["source_category"] == category for r in selected)
        for category in {r["source_category"] for r in selected}
    }
    assert set(counts.values()) == {3, 4}
    assert len({r["image_sha256"] for r in selected}) == 32


def test_selection_rejects_non_train_or_duplicate_content():
    rows = _rows()
    rows[0]["split"] = "test"
    with pytest.raises(ValueError, match="Non-Train"):
        select_fit_rows(rows, 32)
    rows = _rows()
    rows[1]["image_sha256"] = rows[0]["image_sha256"]
    with pytest.raises(ValueError, match="Duplicate"):
        select_fit_rows(rows, 32)


def test_only_text_gate_and_projection_are_trainable():
    class Query(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dynamic_generator = DynamicQueryGenerator(
                128,
                DynamicQueryConfig(
                    base_queries=24,
                    concept_queries=8,
                    text_queries=0,
                    use_task=False,
                    use_concept=True,
                    use_text=True,
                    fuse_text_into_base=True,
                ),
            )

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.stage2_model = torch.nn.Module()
            self.stage2_model.query_model = Query()
            self.other = torch.nn.Linear(4, 4)

    model = Model()
    gate, projection, names = trainable_parameters(model)
    assert len(names) == 3
    assert set(names) == {
        "stage2_model.query_model.dynamic_generator.condition_scales.text",
        "stage2_model.query_model.dynamic_generator.condition_projections.text.weight",
        "stage2_model.query_model.dynamic_generator.condition_projections.text.bias",
    }
    assert gate.requires_grad and all(p.requires_grad for p in projection.parameters())
    assert not model.other.weight.requires_grad

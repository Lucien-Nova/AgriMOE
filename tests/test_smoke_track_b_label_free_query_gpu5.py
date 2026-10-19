"""CPU-only checks for the Train-only zero-init task/question Query fork."""

from copy import deepcopy
from types import SimpleNamespace

import torch

from agrimoe.models.query_former.dynamic import DynamicQueryConfig, DynamicQueryGenerator
from scripts.smoke_track_b_label_free_query_gpu5 import fork_query, select_smoke


def test_smoke_identity_uses_public_image_hashes_not_answers():
    rows = [
        {
            "sample_id": f"s{i}",
            "split": "train",
            "image_sha256": f"{i:064x}",
            "answer_mode": "generation" if i < 3 else "short",
            "answer": "secret",
        }
        for i in range(6)
    ]
    chosen = select_smoke(rows, {rows[0]["image_sha256"]})
    copy = deepcopy(rows)
    for row in copy:
        row["answer"] = "changed-reference"
    assert [r["sample_id"] for r in chosen] == [
        r["sample_id"] for r in select_smoke(copy, {rows[0]["image_sha256"]})
    ]
    assert {r["answer_mode"] for r in chosen} == {"generation", "short"}


def test_zero_initialized_fused_text_matches_parent_no_concept():
    old = DynamicQueryGenerator(
        128,
        DynamicQueryConfig(
            base_queries=24, concept_queries=8, use_task=False, use_concept=True, use_text=False
        ),
    )
    query = SimpleNamespace(dynamic_generator=old, query_former=SimpleNamespace(hidden_dim=128))
    model = SimpleNamespace(stage2_model=SimpleNamespace(query_model=query))
    base = torch.randn(2, 24, 128)
    args = dict(
        task_embedding=torch.randn(2, 128),
        task_mask=torch.ones(2, dtype=torch.bool),
        concept_embedding=torch.zeros(2, 128),
        concept_mask=torch.zeros(2, dtype=torch.bool),
        text_embedding=torch.randn(2, 128),
        text_mask=torch.ones(2, dtype=torch.bool),
    )
    before = old(base, **args)
    new = fork_query(model)
    after = new(base, **args)
    assert torch.equal(before["query_valid_mask"], after["query_valid_mask"])
    assert torch.equal(before["dynamic_queries"], after["dynamic_queries"])
    assert int(after["query_valid_mask"].sum(dim=1).min()) == 24
    assert new.config.use_text and new.config.fuse_text_into_base
    assert not new.config.use_task
    assert float(new.condition_scales["text"].detach()) == 0.0

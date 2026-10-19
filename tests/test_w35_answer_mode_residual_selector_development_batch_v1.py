from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from agrimoe.data import (
    AgriculturalSemantics,
    ConceptVocabulary,
    Stage2Collator,
    Stage2Sample,
)
from agrimoe.data.semantics import CONCEPT_FIELDS
from scripts.evaluate_w35_answer_mode_residual_selector_development_batch_v1 import (
    blind_generation_batch,
    fixed_chunks,
    process_is_same,
    validate_amendment,
)


def _sample(name: str):
    return SimpleNamespace(
        stage2=Stage2Sample(
            name,
            torch.ones(2, 4),
            torch.zeros(2, dtype=torch.long),
            AgriculturalSemantics(
                task_id=1,
                task_description="description",
                crop=("tomato",),
                disease=("blight",),
            ),
        ),
        question=f"Describe {name}",
        answer_mode="generation",
        options=(),
        valid_letters=(),
    )


def test_blind_generation_batch_strips_answers_and_concepts() -> None:
    categories = {field: () for field in CONCEPT_FIELDS}
    categories.update(crop=("tomato",), disease=("blight",))
    collator = Stage2Collator(ConceptVocabulary("fixture", categories))
    batch = blind_generation_batch([_sample("a"), _sample("b")], collator)
    assert batch.questions == ("Describe a", "Describe b")
    assert batch.answers == ("", "")
    assert batch.answer_modes == ("generation", "generation")
    assert batch.stage2.sample_ids == ("a", "b")
    assert not batch.stage2.concept_mask.any()
    assert not batch.stage2.concept_targets.any()


def test_blind_generation_batch_rejects_mixed_mode() -> None:
    categories = {field: () for field in CONCEPT_FIELDS}
    collator = Stage2Collator(ConceptVocabulary("fixture", categories))
    sample = _sample("a")
    sample.answer_mode = "short"
    with pytest.raises(ValueError, match="generation"):
        blind_generation_batch([sample], collator)


def test_fixed_chunks_are_stable_and_cover_remainder() -> None:
    assert [list(chunk) for chunk in fixed_chunks(10, 4)] == [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [8, 9],
    ]


def test_process_identity_uses_pid_and_start_ticks() -> None:
    pid = os.getpid()
    start_ticks = int(Path(f"/proc/{pid}/stat").read_text().split()[21])
    assert process_is_same({"pid": pid, "start_ticks": start_ticks})
    assert not process_is_same({"pid": pid, "start_ticks": start_ticks + 1})


def test_amendment_freezes_batch_sizes_and_test_boundary() -> None:
    config = {
        "schema_version": 1,
        "status": "AGRIMOE_ANSWER_MODE_RESIDUAL_DEVELOPMENT_BATCH4_REGISTERED",
        "scope": "Development engineering retry; same model/router/gates, batch-4 generation only",
        "external_model_name": "AgriMoE",
        "generation_batch_size": 4,
        "structured_batch_size": 1,
        "replay_count": 32,
        "replay_policy": "all_32_raw_rows_byte_semantically_exact_before_full_inference",
        "scientific_change": False,
        "parameter_updates": 0,
        "test_forwards": 0,
        "formal_test_authorized": False,
        "automatic_promotion": False,
        "gpu_uuid": "GPU-6277c062-34f6-99c8-c94b-728ea2a63b82",
        "source_development_config": {
            "path": "source",
            "sha256": "b6a734a3ad76c57738ed61f735294e255b255b40cadf2c8006f9cd3384584520",
        },
        "source_process": {
            "pid": 1,
            "start_ticks": 2,
            "action": "must_exit_before_batch4_gpu",
        },
    }
    validate_amendment(config)
    for key, value in (("generation_batch_size", 8), ("test_forwards", 1)):
        changed = dict(config)
        changed[key] = value
        with pytest.raises(ValueError):
            validate_amendment(changed)

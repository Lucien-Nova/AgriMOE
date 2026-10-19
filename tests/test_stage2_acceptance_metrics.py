from __future__ import annotations

import torch

from agrimoe.data import AgriculturalSemantics, Stage2Sample, VisionLanguageSample
from scripts.train_stage2_vlm_acceptance import (
    assess_gate,
    balanced_unique_indices,
    dataset_name,
    development_primary_score,
)


def sample(sample_id: str) -> VisionLanguageSample:
    stage2 = Stage2Sample(
        sample_id=sample_id,
        visual_tokens=torch.zeros(2, 4),
        modality_ids=torch.zeros(2, dtype=torch.long),
        semantics=AgriculturalSemantics(task_id=0, task_description="task"),
    )
    return VisionLanguageSample(stage2, "question", "answer")


def result(mode: str, token_f1: float, macro_f1: float) -> dict:
    return {
        "query_mode": mode,
        "vlm": {
            "loss": 1.0,
            "token_f1": token_f1,
            "macro_dataset_task_token_f1": macro_f1,
        },
        "stage2": {"query_task_separation": 0.01},
        "attention_path": __file__,
    }


def test_dataset_name_uses_stable_sample_prefix() -> None:
    assert dataset_name(sample("cddm-1")) == "CDDM"
    assert dataset_name(sample("plant-expert-1")) == "PlantExpertVQA"


def test_primary_score_prefers_macro_dataset_task_metric() -> None:
    assert development_primary_score(result("full", 0.9, 0.4)) == 0.4


def test_acceptance_gate_uses_macro_score_instead_of_overall_score() -> None:
    results = [
        result("fixed", 0.1, 0.2),
        result("no-task", 0.2, 0.3),
        result("no-concept", 0.3, 0.35),
        result("full", 0.05, 0.4),
    ]

    assert assess_gate(results)["passed"]


def test_balanced_selection_excludes_blank_question_or_answer() -> None:
    records = [
        {"task": "visual_description", "image": "blank", "question": "", "answer": "x"},
        {
            "task": "visual_description",
            "image": "valid-a",
            "question": "question",
            "answer": "answer",
        },
        {
            "task": "plant_identification",
            "image": "valid-b",
            "question": "question",
            "answer": "answer",
        },
    ]

    selected = balanced_unique_indices(
        records,
        2,
        lambda row: row["task"],
        lambda row: row["image"],
        lambda row: bool(row["question"].strip() and row["answer"].strip()),
    )

    assert selected == [1, 2]

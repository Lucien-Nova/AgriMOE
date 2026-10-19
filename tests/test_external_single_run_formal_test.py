import json

import pytest

from scripts import run_external_single_run_formal_test as runner


def record(question_id="q1"):
    return {
        "sample_id": "image.png",
        "question_id": question_id,
        "dataset": "Example",
        "split": "test",
        "task_category": "short",
        "question": "What is shown?",
        "image_paths": ["/tmp/image.png"],
        "image_labels": [],
        "answer_mode": "short",
        "options": [],
        "valid_letters": [],
        "prompt": {"system": "system", "user": "user", "max_new_tokens": 32},
    }


def test_reference_free_job_rejects_answers_and_duplicate_identity():
    runner.validate_reference_free_records([record()], 1)
    leaked = {**record(), "answer": "secret"}
    with pytest.raises(ValueError, match="reference leaked"):
        runner.validate_reference_free_records([leaked], 1)
    with pytest.raises(ValueError, match="duplicate"):
        runner.validate_reference_free_records([record(), record()], 2)


def test_resume_is_bound_to_checkpoint_and_order(tmp_path):
    path = tmp_path / "predictions.jsonl"
    row = {
        "sample_id": "image.png",
        "question_id": "q1",
        "dataset": "Example",
        "split": "test",
        "prediction": "crop",
        "model_id": "geochat_7b",
        "checkpoint_sha256": "abc",
    }
    path.write_text(json.dumps(row) + "\n")
    assert len(
        runner.read_resume(
            path, [record()], model_id="geochat_7b", checkpoint_sha256="abc"
        )
    ) == 1
    with pytest.raises(ValueError, match="checkpoint drift"):
        runner.read_resume(
            path, [record()], model_id="geochat_7b", checkpoint_sha256="changed"
        )

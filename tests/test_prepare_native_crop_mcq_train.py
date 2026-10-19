from collections import Counter

import pytest

from scripts.prepare_native_crop_mcq_train import make_mcq


def sources():
    labels = ["apple", "corn", "tomato", "rice"] * 4
    rows = [
        {
            "sample_id": str(i),
            "task_id": 1,
            "split": "train",
            "question": "Source?",
            "image_sha256": str(i),
            "pair_id": "image:" + str(i),
        }
        for i in range(len(labels))
    ]
    metadata = {str(i): {"crop": [label]} for i, label in enumerate(labels)}
    return rows, metadata


def test_labels_match_unique_options_with_balanced_global_letters():
    rows, metadata = sources()
    public, refs = make_mcq(rows, metadata, 4)
    assert Counter(r["answer"] for r in refs) == {"A": 4, "B": 4, "C": 4, "D": 4}
    for r, truth in zip(public, refs):
        assert len(set(r["options"])) == 4
        assert r["options"][r["valid_letters"].index(truth["answer"])] == truth["source_crop_label"]
        assert "answer" not in r and "source_crop_label" not in r
    assert rows[0]["question"] == "Source?"
    assert make_mcq(rows, metadata, 4) == (public, refs)


def test_non_train_or_insufficient_classes_are_rejected():
    rows, metadata = sources()
    rows[0]["split"] = "test"
    with pytest.raises(PermissionError):
        make_mcq(rows, metadata, 4)
    rows, metadata = sources()
    for value in metadata.values():
        value["crop"] = ["apple"]
    with pytest.raises(ValueError):
        make_mcq(rows, metadata, 4)


def test_every_full_question_has_each_letter_correct_once():
    from collections import defaultdict

    rows, metadata = sources()
    public, refs = make_mcq(rows, metadata, 4)
    by_question = defaultdict(Counter)
    for row, truth in zip(public, refs):
        by_question[row["question"]][truth["answer"]] += 1
    assert all(c == {"A": 1, "B": 1, "C": 1, "D": 1} for c in by_question.values())

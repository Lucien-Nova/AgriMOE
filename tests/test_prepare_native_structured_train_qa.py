import pytest

from scripts.prepare_native_structured_train_qa import generated_examples


def record(sid, task, split="train"):
    return {
        "sample_id": sid,
        "task_id": task,
        "split": split,
        "question": "Original?",
        "answer_mode": "short",
        "image_sha256": sid,
        "pair_id": "image:" + sid,
    }


def test_generated_targets_are_fit_only_and_labels_not_in_public_inputs():
    rows = [record("a", 1), record("b", 1), record("c", 2), record("d", 2)]
    metadata = {
        "a": {"crop": ["tomato"]},
        "b": {"crop": ["peas"]},
        "c": {"disease": ["healthy"]},
        "d": {"disease": ["common_rust"]},
    }
    public, refs, omitted = generated_examples(rows, metadata, 1)
    assert len(public) == 8 and not omitted
    assert rows[0]["question"] == "Original?"
    assert all("crop" not in r and "disease" not in r and "answer" not in r for r in public)
    assert {r["answer"] for r in refs if r["target_kind"] == "crop_name"} == {"tomato", "pea"}
    assert {r["answer"] for r in refs if r["target_kind"] == "health_state"} == {
        "Healthy",
        "Diseased",
    }
    assert sum(r["answer"] == "Yes" for r in refs) == sum(r["answer"] == "No" for r in refs) == 2
    a = [r for r in public if r["sample_id"].endswith("named_negative")][0]
    assert "pea plant" in a["question"]


def test_unknown_health_is_not_fabricated():
    public, refs, omitted = generated_examples([record("c", 2)], {"c": {"disease": None}}, 1)
    assert public == refs == [] and omitted == {"ambiguous_health": 1}


def test_test_partition_is_rejected_before_target_creation():
    with pytest.raises(PermissionError):
        generated_examples([record("a", 1, "test")], {"a": {"crop": ["tomato"]}}, 1)


def test_metadata_join_is_exact_and_multiple_labels_are_not_collapsed():
    with pytest.raises(ValueError, match="identities"):
        generated_examples([record("a", 1)], {}, 1)
    public, refs, omitted = generated_examples(
        [record("a", 1), record("b", 2)],
        {"a": {"crop": ["tomato", "potato"]}, "b": {"disease": ["healthy", "rust"]}},
        1,
    )
    assert public == refs == []
    assert omitted == {"ambiguous_crop": 1, "ambiguous_health": 1}


def test_imbalanced_source_crops_have_equal_yes_no_question_counts():
    import re
    from collections import Counter

    rows = [record(str(i), 1) for i in range(10)]
    labels = ["tomato"] * 4 + ["rice"] * 3 + ["corn"] * 2 + ["apple"]
    metadata = {str(i): {"crop": [crop]} for i, crop in enumerate(labels)}
    public, refs, _ = generated_examples(rows, metadata, 12)
    by_id = {r["sample_id"]: r for r in refs}
    counts = {"Yes": Counter(), "No": Counter()}
    for row in public:
        ref = by_id[row["sample_id"]]
        if ref["target_kind"].startswith("named_"):
            asked = re.match(r"Is this a (.+) plant\?", row["question"]).group(1)
            counts[ref["answer"]][asked] += 1
            actual = metadata[ref["source_question_id"]]["crop"][0]
            assert (asked == actual) == (ref["answer"] == "Yes")
    assert counts["Yes"] == counts["No"] == Counter(labels)


def test_impossible_matching_rejects_without_fabricating_or_resampling_images():
    rows = [record(str(i), 1) for i in range(4)]
    metadata = {str(i): {"crop": ["tomato" if i < 3 else "rice"]} for i in range(4)}
    with pytest.raises(ValueError, match="majority"):
        generated_examples(rows, metadata, 12)

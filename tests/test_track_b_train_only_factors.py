"""Train-only cohort selection must never consult model answers or evaluation rows."""

from copy import deepcopy

import pytest

from scripts.audit_track_b_train_only_factors import CONDITIONS, select_fixed_cohort


def cohort_fixture():
    return [
        {
            "sample_id": f"q{category}-{index}",
            "split": "train",
            "source_category": f"category-{category}",
            "image_sha256": f"{category:02x}{index:062x}",
            "answer": f"secret-answer-{index}",
        }
        for category in range(9)
        for index in range(3)
    ]


def test_public_image_selection_is_deterministic_and_answer_blind():
    records = cohort_fixture()
    excluded = {records[0]["image_sha256"]}
    first = select_fixed_cohort(records, excluded, per_category=2)
    changed = deepcopy(records)
    for row in changed:
        row["answer"] = "entirely-different-reference"
    second = select_fixed_cohort(changed, excluded, per_category=2)
    assert [x["sample_id"] for x in first] == [x["sample_id"] for x in second]
    assert len(first) == 18
    assert excluded.isdisjoint({x["image_sha256"] for x in first})


def test_fails_closed_when_train_identity_or_group_missing():
    with pytest.raises(ValueError, match="Insufficient"):
        select_fixed_cohort(cohort_fixture(), set(), per_category=4)
    with pytest.raises(ValueError, match="nine"):
        select_fixed_cohort(cohort_fixture()[:-3], set(), per_category=1)
    only_test = cohort_fixture()
    only_test[0]["split"] = "test"
    assert only_test[0] not in select_fixed_cohort(only_test, set(), per_category=1)


def test_factors_only_change_one_condition_at_a_time():
    assert len(CONDITIONS) == 5
    for left, right in zip(CONDITIONS, CONDITIONS[1:]):
        assert sum(a != b for a, b in zip(left[1:], right[1:])) == 1

"""Frozen Train image group split ignores answer and excludes prior support."""

from copy import deepcopy

import pytest

from scripts.prepare_track_b_label_free_pilot_split import freeze_split


def fake_rows():
    return [
        {
            "sample_id": f"s{task}-{index}",
            "split": "train",
            "source_category": f"T{task}",
            "image_sha256": f"{task:02x}{index:062x}",
            "answer": "secret",
        }
        for task in range(9)
        for index in range(5)
    ]


def test_split_by_public_image_sha_and_source_category():
    rows = fake_rows()
    excluded = {rows[0]["image_sha256"]}
    fit, val = freeze_split(rows, excluded, 2, 1)
    mutated = deepcopy(rows)
    for row in mutated:
        row["answer"] = "different"
    new_fit, new_val = freeze_split(mutated, excluded, 2, 1)
    assert [r["sample_id"] for r in fit] == [r["sample_id"] for r in new_fit]
    assert [r["sample_id"] for r in val] == [r["sample_id"] for r in new_val]
    assert len(fit) == 18 and len(val) == 9
    assert not ({r["image_sha256"] for r in fit} & {r["image_sha256"] for r in val})
    assert excluded.isdisjoint({r["image_sha256"] for r in fit + val})


def test_split_fails_when_capacity_or_identity_invalid():
    with pytest.raises(ValueError, match="Not enough"):
        freeze_split(fake_rows(), set(), 4, 2)
    with pytest.raises(ValueError, match="all nine"):
        freeze_split(fake_rows()[:-5], set(), 2, 1)

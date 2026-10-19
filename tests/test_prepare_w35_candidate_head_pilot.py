from copy import deepcopy

import pytest

from scripts.prepare_w35_candidate_head_pilot import GEN_TASKS, SHORT_TASKS, choose


def rows():
    output = []
    for category in sorted(SHORT_TASKS | GEN_TASKS):
        for i in range(32):
            sid = f"{category}:{i}"
            output.append(
                {
                    "sample_id": sid,
                    "source_category": category,
                    "image_sha256": sid,
                    "split": "train",
                    "answer": "private",
                }
            )
    return output


def test_identity_selection_ignores_answers_and_has_disjoint_partitions():
    source = rows()
    before = choose(source, 8, 4)
    changed = deepcopy(source)
    for row in changed:
        row["answer"] = "other"
    after = choose(changed, 8, 4)
    assert {k: [r["sample_id"] for r in v] for k, v in before.items()} == {
        k: [r["sample_id"] for r in v] for k, v in after.items()
    }
    all_sha = [r["image_sha256"] for part in before.values() for r in part]
    assert len(all_sha) == len(set(all_sha))
    assert len(before["fit"]) == 16 and len(before["validation"]) == 8


def test_refuse_non_train():
    source = rows()
    source[0]["split"] = "test"
    with pytest.raises(PermissionError):
        choose(source, 8, 4)

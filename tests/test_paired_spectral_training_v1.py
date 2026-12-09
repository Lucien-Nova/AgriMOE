from collections import Counter

from scripts.prepare_paired_spectral_training_v1 import (
    av_donors,
    development_rows,
    full_epoch_schedule,
    paired_schedule,
)


def test_paired_schedule_is_deterministic_and_balances_each_update():
    train = [{"sample_id": str(i), "answer": "yes" if i == 0 else "no"} for i in range(5)]
    selected, order = paired_schedule(train, "agriculture_vision", steps=3, batch=4, seed=1)
    assert (selected, order) == paired_schedule(
        train, "agriculture_vision", steps=3, batch=4, seed=1
    )
    assert len(order) == 3
    for batch in order:
        assert Counter(selected[i]["answer"] for i in batch) == {"yes": 2, "no": 2}


def test_av_admission_and_donors_use_different_source_groups():
    rows = [
        {"sample_id": f"{answer}-{group}", "answer": answer, "group_id": str(group)}
        for answer in ("yes", "no")
        for group in range(5)
    ]
    sampled = development_rows(rows, "agriculture_vision", 6, 1)
    assert Counter(row["answer"] for row in sampled) == {"yes": 3, "no": 3}
    mapping = av_donors(sampled)
    assert len({r["sample_id"] for r in mapping.values()}) == len(sampled)
    assert all(mapping[row["sample_id"]]["group_id"] != row["group_id"] for row in sampled)


def test_full_epoch_uses_each_training_record_once_and_keeps_tail():
    rows = [{"sample_id": str(i)} for i in range(13)]
    selected, batches = full_epoch_schedule(rows, batch=8, seed=7)
    assert sorted(selected[i]["sample_id"] for batch in batches for i in batch) == sorted(
        r["sample_id"] for r in rows
    )
    assert [len(batch) for batch in batches] == [8, 5]
    assert (selected, batches) == full_epoch_schedule(rows, batch=8, seed=7)

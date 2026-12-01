from collections import Counter

import pytest

from scripts import agrimoe_four_dataset_ablation_v1 as a


def test_full_slices_skip_excluded_dataset_and_repeat_fixed_cohort(monkeypatch):
    monkeypatch.setattr(a, "COUNTS", {"CDDM": 2, "AgMMU": 1})
    meta = [{"dataset": n} for n in ("CDDM", "EarthVQA", "AgMMU", "CDDM")]
    original = [
        dict(id="test_00", partition="test", indices=[0, 1]),
        dict(id="test_01", partition="test", indices=[2, 3]),
    ]
    jobs = a.jobs_for(meta, original)
    assert len({j["id"] for j in jobs}) == len(a.CONDITIONS) * 2
    for c in a.CONDITIONS:
        assert [i for j in jobs if j["condition"] == c for i in j["indices"]] == [0, 2, 3]
    with pytest.raises(ValueError, match="contiguous"):
        a.jobs_for(meta, original[::-1])


def test_donors_are_bijective_and_preserve_task_even_with_repeated_images():
    meta = [
        dict(dataset="CDDM", task=task, visual_sha256=img, sample_id=str(i))
        for i, (task, img) in enumerate(
            ((0, "x"), (0, "x"), (0, "y"), (0, "z"), (1, "x"), (1, "z"))
        )
    ]
    d = a.wrong_image_map(meta)
    assert Counter(d.values()) == Counter(range(len(meta)))
    assert all(
        meta[i]["task"] == meta[j]["task"] and meta[i]["visual_sha256"] != meta[j]["visual_sha256"]
        for i, j in d.items()
    )
    with pytest.raises(ValueError, match="bijection"):
        a.wrong_image_map(meta[:3])


def test_subset_is_fixed_by_task_and_never_reads_answers():
    names = ("a", "b", "a", "b", "a", "b")
    meta = [dict(dataset="CDDM", sample_id=f"CDDM::test::{i}") for i in range(6)]
    rows = [dict(question_id=i, task_category=t, answer="unused") for i, t in enumerate(names)]
    base = a.subset_cohort(meta, [("CDDM", "test", rows)], quota=2)
    assert Counter(t for _, _, t, _ in base) == {"a": 2, "b": 2}
    alternate = [dict(x, answer="changed") for x in reversed(rows)]
    assert base == a.subset_cohort(meta, [("CDDM", "test", alternate)], quota=2)
    for c in a.CONDITIONS:
        assert [j["indices"] for j in a.subset_jobs(base) if j["condition"] == c] == [
            [x[0] for x in base]
        ]

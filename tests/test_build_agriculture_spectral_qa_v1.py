import numpy as np
import pytest

from scripts.build_agriculture_spectral_qa_v1 import av_group, task_answers, weed_label


def test_tiles_from_the_same_source_image_share_a_group():
    assert av_group("11IE4DKTR_11556-9586-12068-10098") == av_group("11IE4DKTR_6121-684-6633-1196")
    with pytest.raises(ValueError, match="spatial tile ID"):
        av_group("missing_coordinates")


def test_weed_answer_uses_only_the_valid_field_boundary():
    weed = np.array([[True, True], [False, False]])
    valid = np.array([[False, True], [True, True]])
    boundary = np.array([[True, False], [True, True]])
    assert weed_label(weed, valid, boundary) == ("no", 0, 2)
    assert weed_label(weed, valid, np.ones((2, 2), dtype=bool)) == ("yes", 1, 3)
    assert weed_label(weed, valid, np.zeros((2, 2), dtype=bool)) is None


def test_sickle_only_uses_valid_paddy_transplant_days():
    tasks = task_answers({"CROP": "Paddy", "TRANSPLANTING_DAY": "145.0"})
    assert [(task, answer, mode, field) for task, answer, mode, field, _ in tasks] == [
        ("crop_identification", "paddy", "choice", "CROP"),
        ("paddy_transplant_day", 145, "integer", "TRANSPLANTING_DAY"),
    ]
    assert len(task_answers({"CROP": "Paddy", "TRANSPLANTING_DAY": "0"})) == 1
    assert len(task_answers({"CROP": "Banana", "TRANSPLANTING_DAY": "145"})) == 1
    assert task_answers({"CROP": "Sesame", "TRANSPLANTING_DAY": "145"}) == []

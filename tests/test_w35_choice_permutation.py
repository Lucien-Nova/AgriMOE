from dataclasses import dataclass

import pytest

from scripts.w35_choice_permutation import cyclic_choice_record


@dataclass(frozen=True)
class Sample:
    stage2: object
    question: str
    answer: str = "B"
    answer_mode: str = "choice"
    options: tuple = ("Rice", "Corn", "Wheat", "Soybean")
    valid_letters: tuple = ("A", "B", "C", "D")


def make_record():
    return {"sample": Sample(object(), "Keep prefix\n\nOptions:\nA. Rice\nB. Corn\n"
                             "C. Wheat\nD. Soybean\n\n"
                             "Answer with only one uppercase option letter.\nKeep suffix"),
            "candidates": ("A", "B", "C", "D"), "metadata": {"task_id": 8}}


def test_all_shifts_preserve_semantics_and_cover_every_label():
    source = make_record()
    original = source["sample"]
    targets = []
    for shift in range(4):
        result, audit = cyclic_choice_record(source, shift)
        s = result["sample"]
        assert s.options[s.valid_letters.index(s.answer)] == "Corn"
        assert s.stage2 is original.stage2 and result["metadata"] is source["metadata"]
        assert s.question.startswith("Keep prefix\n\n") and s.question.endswith("\nKeep suffix")
        assert s.valid_letters == original.valid_letters
        assert result["candidates"] == source["candidates"]
        assert audit["target_option_semantics_unchanged"]
        targets.append(s.answer)
    assert set(targets) == set(original.valid_letters)
    assert source["sample"] is original and original.options[1] == "Corn" and original.answer == "B"


def test_full_cycle_composition_and_negative_shift():
    source = make_record()
    assert cyclic_choice_record(source, 4)[0] == source
    current = source
    for _ in range(4):
        current, _ = cyclic_choice_record(current, 1)
    assert current == source
    assert cyclic_choice_record(source, -1)[0] == cyclic_choice_record(source, 3)[0]


@pytest.mark.parametrize("shift", [True, "1", 1.5, None])
def test_noninteger_shifts_rejected(shift):
    with pytest.raises(TypeError):
        cyclic_choice_record(make_record(), shift)

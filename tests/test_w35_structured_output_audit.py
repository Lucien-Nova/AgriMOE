from dataclasses import dataclass

import pytest
import torch

from agrimoe.data import AgriculturalSemantics
from scripts.w35_structured_output_audit import blind_structured_batch, public_candidates


def test_candidates_do_not_depend_on_target_coverage_or_spelling():
    dictionary = {"EarthVQA::7::short": {"canonical": ("no", "yes"), "aligned": ("No", "Yes")}}
    arguments = dict(dataset="EarthVQA", task_id=7, answer_mode="short", valid_letters=(),
                     dictionaries=dictionary)
    assert public_candidates(**arguments, variant="canonical_native") == ("no", "yes")
    assert public_candidates(**arguments, variant="aligned_native") == ("No", "Yes")
    with pytest.raises(TypeError):
        public_candidates(**arguments, variant="aligned_native", reference="outside_dictionary")


def test_native_choice_is_generation_and_constrained_variant_uses_only_public_letters():
    arguments = dict(dataset="BigEarthNet-S2", task_id=8, answer_mode="choice",
                     valid_letters=("A", "B", "C", "D"), dictionaries={})
    assert public_candidates(**arguments, variant="canonical_native") == ()
    assert public_candidates(**arguments, variant="aligned_native") == ()
    expected = ("A", "B", "C", "D")
    assert public_candidates(**arguments, variant="aligned_choice_constrained") == expected
    arguments["valid_letters"] = ("A", "A")
    with pytest.raises(ValueError):
        public_candidates(**arguments, variant="aligned_choice_constrained")


@dataclass(frozen=True)
class Stage:
    semantics: AgriculturalSemantics


class PoisonedSample:
    stage2 = Stage(AgriculturalSemantics(task_id=8, task_description="spatial"))
    question = "Public prompt"
    answer_mode = "choice"
    options = ("Rice", "Corn")
    valid_letters = ("A", "B")

    @property
    def answer(self):
        raise AssertionError("Inference inspected the reference")


def test_blind_batch_never_reads_answer():
    def collator(samples):
        assert samples[0].semantics.task_id == 8
        return type("Batch", (), {"concept_mask": torch.zeros(1, dtype=torch.bool)})()
    batch = blind_structured_batch(PoisonedSample(), collator)
    assert batch.answers == ("",) and batch.questions == ("Public prompt",)
    assert batch.valid_letters == (("A", "B"),)


def test_unknown_group_uses_generation_without_consulting_reference():
    assert public_candidates(dataset="unknown", task_id=7, answer_mode="short",
                             valid_letters=(), dictionaries={}, variant="aligned_native") == ()

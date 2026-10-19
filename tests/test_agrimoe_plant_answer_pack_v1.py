from dataclasses import dataclass
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from scripts import agrimoe_plant_answer_pack_v1 as pack


@dataclass
class Sample:
    stage2: object
    question: str
    answer: str
    answer_mode: str = "generation"


def samples():
    rows = []
    index = 0
    for source in pack.SOURCES:
        for entity in pack.ENTITIES:
            for slot in range(6):
                answer = entity if source == "plantexpertvqa" else f"This is {'an' if entity[0] in 'aeiou' else 'a'} {entity} leaf."
                stage = SimpleNamespace(sample_id=f"{source}::{entity}_{slot}", pair_id=f"image{index}",
                                        semantics=SimpleNamespace(task_id=1), visual_tokens=torch.tensor([[float(index)]]))
                rows.append(Sample(stage, "What plant is this?", answer))
                index += 1
    return rows


def test_deterministic_balanced_disjoint_pack_and_negative_provenance():
    pool = samples()
    actual = pack.build_pack(pool)
    assert actual["metadata"] == pack.build_pack(list(reversed(pool)))["metadata"]
    assert len(actual["train"]) == 64 and len(actual["probe"]) == 16
    train_ids = {pack.sample_id(row) for row in actual["train"]}
    assert not train_ids.intersection(pack.sample_id(row) for row in actual["probe"])
    for split, count in (("train", 4), ("probe", 1)):
        rows = actual["metadata"][split]
        assert set(Counter((row["source"], row["entity"]) for row in rows).values()) == {count}
        for sample, negative, record in zip(actual[split], actual["negative_" + split], rows):
            assert sample.stage2 is negative.stage2 and sample.question == negative.question
            assert sample.answer == record["answer"] and negative.answer == record["negative_answer"]
            assert record["negative_donor_id"] in train_ids
            assert record["negative_entity"] != record["entity"]
    assert len(actual["metadata"]["stream_indices"]) == 512
    assert set(actual["metadata"]["exposure_counts"].values()) == {8}


@pytest.mark.parametrize("field,value", [("question", "Is this a corn leaf?"),
    ("answer", "yes"), ("answer", "Zea mays"), ("answer", "grapevine"),
    ("answer", "This is a healthy grape leaf."), ("answer_mode", "choice")])
def test_strict_filter_no_synonym_or_label_repair(field, value):
    sample = samples()[0]
    setattr(sample, field, value)
    assert pack.entity_record(sample) is None


def test_missing_class_stops_without_fallback():
    with pytest.raises(ValueError, match="fewer than8"):
        pack.build_pack(samples()[:20])


def test_duplicate_ids_fail():
    pool = samples()
    with pytest.raises(ValueError, match="duplicate"):
        pack.build_pack(pool + [pool[0]])


def test_visual_overlap_fails_without_resampling():
    pool = samples()
    for row in pool:
        row.stage2.visual_tokens.zero_()
    with pytest.raises(ValueError, match="visual overlap"):
        pack.build_pack(pool)


def test_each_epoch_has_all64_once_and_equal_class_exposures():
    metadata = pack.build_pack(samples())["metadata"]
    for epoch in range(8):
        indices = metadata["stream_indices"][epoch * 64:(epoch + 1) * 64]
        assert sorted(indices) == list(range(64))
        counts = Counter((metadata["train"][index]["source"], metadata["train"][index]["entity"]) for index in indices)
        assert len(counts) == 16 and set(counts.values()) == {4}


def test_budget_generation_and_training_counts_are_consistent():
    assert pack.BUDGET["max_total_fresh_generations"] == (
        pack.BUDGET["max_train_diagnostic_generations"] + pack.BUDGET["max_dev_fresh_generations"])
    assert pack.BUDGET["max_training_teacher_forced_sample_forwards"] == 2 * 64 * 8 * 2
    assert pack.TRAINING["training_capacity_factor"] == 1.25
    assert pack.TRAINING["eval_capacity_factor"] == 2.

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from scripts.external_compound_identity import for_scoring_rows


def make_row(**overrides) -> dict:
    return {
        "sample_id": "shared-image",
        "dataset": "D1",
        "split": "synthetic",
        "question_id": "q1",
        "task_category": "count",
        "answer_mode": "numeric",
        "prediction": "3",
        "reference": "3",
        "options": [],
        "valid_letters": [],
        "metadata": {"source_order": [2, 1]},
        **overrides,
    }


@pytest.mark.parametrize("field", ["question_id", "dataset", "split"])
def test_shared_sample_ids_allow_distinct_compound_identities(field):
    first = make_row()
    second = {**first, field: first[field] + "-other"}
    converted = for_scoring_rows([first, second])
    assert len({row["sample_id"] for row in converted}) == 2
    assert [json.loads(row["sample_id"]) for row in converted] == [
        [row["dataset"], row["split"], row["question_id"]] for row in (first, second)
    ]


@pytest.mark.parametrize("sample_ids", [("same", "same"), ("first", "second")])
def test_duplicate_compound_identity_is_rejected_without_mutating_input(sample_ids):
    rows = [make_row(sample_id=sample_id) for sample_id in sample_ids]
    before = deepcopy(rows)
    with pytest.raises(ValueError, match="duplicate compound identity"):
        for_scoring_rows(rows)
    assert rows == before


@pytest.mark.parametrize("field", ["dataset", "split", "question_id"])
def test_missing_identity_field_is_rejected(field):
    row = make_row()
    del row[field]
    with pytest.raises(ValueError, match=field + " must be a nonempty string"):
        for_scoring_rows([row])


@pytest.mark.parametrize("field", ["dataset", "split", "question_id"])
@pytest.mark.parametrize("value", ["", None, 0, 1.5, False, [], {}, b"question"])
def test_nonstring_or_empty_identity_field_is_rejected(field, value):
    with pytest.raises(ValueError, match=field + " must be a nonempty string"):
        for_scoring_rows([make_row(**{field: value})])


def test_delimiters_and_unicode_have_collision_free_compact_json_ids():
    identities = [
        ["a::b", "c", "问题"],
        ["a", "b::c", "问题"],
        ["a", "b", "c::问题"],
        ["农场🌾", '分割,"\\\n', "问题::编号"],
        ["D", "S", "问"],
    ]
    rows = [
        make_row(dataset=dataset, split=split, question_id=question_id)
        for dataset, split, question_id in identities
    ]
    scoring_ids = [row["sample_id"] for row in for_scoring_rows(rows)]
    assert len(set(scoring_ids)) == len(identities)
    assert [json.loads(sample_id) for sample_id in scoring_ids] == identities
    assert scoring_ids[-1] == '["D","S","问"]'
    assert "农场🌾" in scoring_ids[-2]


def test_empty_input_returns_a_new_empty_list():
    rows = []
    converted = for_scoring_rows(rows)
    assert converted == []
    assert converted is not rows


def test_source_order_and_all_other_fields_are_preserved_without_mutation():
    rows = [make_row(question_id=question_id) for question_id in ("q3", "q1", "q2")]
    before = deepcopy(rows)
    converted = for_scoring_rows(rows)
    assert rows == before
    assert converted is not rows
    assert [row["question_id"] for row in converted] == ["q3", "q1", "q2"]
    for source, scoring in zip(rows, converted):
        assert scoring is not source
        assert scoring.keys() == source.keys()
        assert {key: value for key, value in scoring.items() if key != "sample_id"} == {
            key: value for key, value in source.items() if key != "sample_id"
        }


@pytest.mark.parametrize("dataset", [None, "D1", "D2"])
def test_frozen_scorer_preserves_all_nonidentity_results_on_synthetic_rows(dataset):
    from agrimoe.evaluation.formal_vlm import score_prediction_rows

    rows = [
        make_row(sample_id="source-3", question_id="q3", prediction="4"),
        make_row(
            sample_id="source-1",
            question_id="q1",
            dataset="D2",
            task_category="text",
            answer_mode="short",
            prediction="green leaf",
            reference="dry leaf",
        ),
        make_row(sample_id="source-4", question_id="q4"),
        make_row(
            sample_id="source-2",
            question_id="q2",
            dataset="D2",
            task_category="area",
            answer_mode="bbox",
            prediction="[0.0, 0.0, 1.0, 1.0]",
            reference="[0.0, 0.0, 0.5, 1.0]",
        ),
        make_row(
            sample_id="source-5",
            question_id="q5",
            dataset="D2",
            task_category="choice",
            answer_mode="choice",
            prediction="",
            reference="A",
            valid_letters=["A", "B"],
            options=["green", "brown"],
        ),
    ]
    if dataset is not None:
        rows = [row for row in rows if row["dataset"] == dataset]
    source_before = deepcopy(rows)
    converted = for_scoring_rows(rows)
    original_report = score_prediction_rows(rows)
    converted_report = score_prediction_rows(converted)
    assert rows == source_before
    assert {key: value for key, value in original_report.items() if key != "per_sample"} == {
        key: value for key, value in converted_report.items() if key != "per_sample"
    }
    assert len(original_report["per_sample"]) == len(converted_report["per_sample"]) == len(rows)
    for source, scoring, original, mapped in zip(
        rows, converted, original_report["per_sample"], converted_report["per_sample"]
    ):
        assert original["sample_id"] == source["sample_id"]
        assert mapped["sample_id"] == scoring["sample_id"]
        assert {key: value for key, value in original.items() if key != "sample_id"} == {
            key: value for key, value in mapped.items() if key != "sample_id"
        }
    if dataset is None:
        assert set(original_report["per_task"]) == {
            "D1::count", "D2::text", "D2::area", "D2::choice"
        }
        assert original_report["micro"] != original_report["macro_task"]

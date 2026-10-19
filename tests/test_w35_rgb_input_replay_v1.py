"""CPU-only contract tests using synthetic records, tensors, and temporary files."""

import hashlib
import json
import math
from pathlib import Path

import pytest
import torch

from scripts.replay_w35_rgb_input_cache_v1 import (
    public_record,
    select_cases,
    tensor_comparison,
    verify_bound,
    write_new_json,
)

REQUIRED_STR_FIELDS = (
    "dataset", "sample_id", "question_id", "pair_id", "task", "question",
    "image_reference",
)
ERROR_FIELDS = ("max_abs_diff", "mean_abs_diff", "rmse")
COMPARISON_FIELDS = {
    "shape_matches", "dtype_matches", "bitwise_equal", "numeric_equal_nan",
    "valid", "difference_count", *ERROR_FIELDS,
}


def record(index=0, dataset="source-a"):
    return {
        "dataset": dataset,
        "sample_id": f"sample-{index}",
        "question_id": f"question-{index}",
        "pair_id": f"pair-{index}",
        "task_id": 0,
        "task": "visual_question",
        "question": "What is visible in the image?",
        "image_reference": f"synthetic-{index}.png",
        "image_container": None,
    }


def assert_flags(result, *, bitwise=False, numeric=False, valid=True,
                 shape=True, dtype=True):
    assert COMPARISON_FIELDS <= result.keys()
    assert result["shape_matches"] is shape
    assert result["dtype_matches"] is dtype
    assert result["bitwise_equal"] is bitwise
    assert result["numeric_equal_nan"] is numeric
    assert result["valid"] is valid


def assert_errors(result, maximum, mean, rmse):
    for field, expected in zip(ERROR_FIELDS, (maximum, mean, rmse)):
        if expected is None:
            assert result[field] is None
        else:
            assert result[field] == pytest.approx(expected, rel=1e-12, abs=0)


def test_public_record_discards_label_canaries_and_unknown_fields():
    expected = record()
    canary = "FORBIDDEN_LABEL_CANARY_7d291e"
    source = {
        **expected,
        "answer": canary,
        "crop": canary,
        "disease": canary,
        "reference": canary,
        "labels": [canary],
        "unlisted_metadata": {"annotation": canary},
    }
    result = public_record(source)
    assert result == expected
    assert canary not in json.dumps(result)
    source.update(answer="changed answer", crop="changed crop", disease="changed disease")
    assert public_record(source) == expected


@pytest.mark.parametrize("container", [None, "synthetic-images.zip"])
def test_public_record_preserves_optional_image_container(container):
    source = {**record(), "image_container": container}
    assert public_record(source) == source


def test_public_record_missing_image_container_becomes_none():
    source = record()
    del source["image_container"]
    assert public_record(source) == {**source, "image_container": None}


@pytest.mark.parametrize("field", (*REQUIRED_STR_FIELDS, "task_id"))
def test_public_record_rejects_missing_required_fields(field):
    source = record()
    del source[field]
    with pytest.raises(ValueError):
        public_record(source)


@pytest.mark.parametrize("field", REQUIRED_STR_FIELDS)
@pytest.mark.parametrize("value", [None, "", 1, False, [], {}],
                         ids=["null", "empty", "integer", "boolean", "list", "dict"])
def test_public_record_rejects_empty_or_non_string_required_fields(field, value):
    with pytest.raises(ValueError):
        public_record({**record(), field: value})


@pytest.mark.parametrize("task_id", [-1, True, False, 1.0, "1", None, {}, []],
                         ids=["negative", "true", "false", "float", "string",
                              "null", "dict", "list"])
def test_public_record_rejects_invalid_task_id(task_id):
    with pytest.raises(ValueError):
        public_record({**record(), "task_id": task_id})


@pytest.mark.parametrize("task_id", [0, 7])
def test_public_record_accepts_nonnegative_integer_task_id(task_id):
    source = {**record(), "task_id": task_id}
    assert public_record(source) == source


def test_select_cases_uses_first_sample_per_dataset_in_original_order():
    records = [
        {**record(index, dataset), "answer": "FORBIDDEN_LABEL_CANARY"}
        for index, dataset in enumerate(("zeta", "zeta", "alpha", "middle", "alpha"))
    ]
    cases = select_cases(records, shard_size=256)
    assert cases == [
        {
            "dataset": dataset,
            "row_index": index,
            "sample_id": f"sample-{index}",
            "question_id": f"question-{index}",
            "shard_name": "train-00000",
            "offset": index,
            "visual_rows": list(range(5)),
            "text_rows": list(range(5)),
        }
        for dataset, index in (("zeta", 0), ("alpha", 2), ("middle", 3))
    ]


def test_select_cases_does_not_deduplicate_sample_ids_across_datasets():
    records = [record(0, "source-a"), record(0, "source-b"), record(1, "source-a")]
    cases = select_cases(records)
    assert [(case["dataset"], case["row_index"], case["sample_id"]) for case in cases] == [
        ("source-a", 0, "sample-0"), ("source-b", 1, "sample-0"),
    ]


@pytest.mark.parametrize(
    "size,index,shard_name,offset,visual_rows,text_rows",
    [
        (1, 0, "train-00000", 0, [0], [0]),
        (20, 7, "train-00000", 7, list(range(8)), list(range(16))),
        (20, 8, "train-00000", 8, list(range(8, 16)), list(range(16))),
        (20, 15, "train-00000", 15, list(range(8, 16)), list(range(16))),
        (20, 16, "train-00000", 16, list(range(16, 20)), list(range(16, 20))),
        (20, 19, "train-00000", 19, list(range(16, 20)), list(range(16, 20))),
        (270, 247, "train-00000", 247, list(range(240, 248)), list(range(240, 256))),
        (270, 248, "train-00000", 248, list(range(248, 256)), list(range(240, 256))),
        (270, 255, "train-00000", 255, list(range(248, 256)), list(range(240, 256))),
        (270, 256, "train-00001", 0, list(range(256, 264)), list(range(256, 270))),
        (270, 264, "train-00001", 8, list(range(264, 270)), list(range(256, 270))),
        (270, 269, "train-00001", 13, list(range(264, 270)), list(range(256, 270))),
        (517, 511, "train-00001", 255, list(range(504, 512)), list(range(496, 512))),
        (517, 512, "train-00002", 0, list(range(512, 517)), list(range(512, 517))),
        (517, 516, "train-00002", 4, list(range(512, 517)), list(range(512, 517))),
    ],
    ids=["single-row", "visual-end", "visual-start", "text-end", "text-start",
         "partial-first-shard", "last-visual-group-before", "last-visual-group-start",
         "first-shard-end", "second-shard-start", "partial-visual-group-start",
         "partial-second-shard", "second-shard-end", "third-shard-start",
         "partial-third-shard"],
)
def test_select_cases_group_boundaries_and_truncated_shards(
    size, index, shard_name, offset, visual_rows, text_rows,
):
    records = [record(row, "selected" if row == index else "filler") for row in range(size)]
    cases = select_cases(records)
    selected = [case for case in cases if case["dataset"] == "selected"]
    assert selected == [{
        "dataset": "selected",
        "row_index": index,
        "sample_id": f"sample-{index}",
        "question_id": f"question-{index}",
        "shard_name": shard_name,
        "offset": offset,
        "visual_rows": visual_rows,
        "text_rows": text_rows,
    }]


def test_select_cases_rejects_empty_records():
    with pytest.raises(ValueError):
        select_cases([])


@pytest.mark.parametrize("shard_size", [-256, 0, 8, 16, 255, 257, 512])
def test_select_cases_rejects_shard_sizes_other_than_256(shard_size):
    with pytest.raises(ValueError):
        select_cases([record()], shard_size=shard_size)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32,
                                  torch.float64, torch.int64])
def test_tensor_comparison_identical_values(dtype):
    expected = torch.tensor([[1, 2], [3, 4]], dtype=dtype, device="cpu")
    result = tensor_comparison(expected.clone(), expected)
    assert_flags(result, bitwise=True, numeric=True)
    assert_errors(result, 0, 0, 0)
    assert result["difference_count"] == 0


def test_tensor_comparison_tiny_finite_difference_is_valid_but_not_equal():
    expected = torch.tensor([1, 2, 3, 4], dtype=torch.float64, device="cpu")
    observed = expected.clone()
    delta = 2.0 ** -40
    observed[2] += delta
    result = tensor_comparison(observed, expected)
    assert_flags(result)
    assert_errors(result, delta, delta / 4, delta / 2)
    assert result["difference_count"] == 1


def test_tensor_comparison_reports_absolute_errors_and_difference_count():
    observed = torch.tensor([-3, 2, 8, 0], dtype=torch.float64, device="cpu")
    expected = torch.tensor([-1, 2, 4, 1], dtype=torch.float64, device="cpu")
    result = tensor_comparison(observed, expected)
    assert_flags(result)
    assert_errors(result, 4, 7 / 4, math.sqrt(21 / 4))
    assert result["difference_count"] == 3


def test_tensor_comparison_matching_nan_is_invalid_by_default():
    expected = torch.tensor([1, float("nan"), 3], dtype=torch.float64, device="cpu")
    result = tensor_comparison(expected.clone(), expected)
    assert_flags(result, bitwise=True, numeric=True, valid=False)
    assert_errors(result, 0, 0, 0)


@pytest.mark.parametrize("allow_nan", [False, True])
def test_tensor_comparison_all_nan_rgb_wavelength_metadata(allow_nan):
    expected = torch.full((3,), float("nan"), dtype=torch.float32, device="cpu")
    result = tensor_comparison(expected.clone(), expected, allow_nan=allow_nan)
    assert_flags(result, bitwise=True, numeric=True, valid=allow_nan)
    assert_errors(result, None, None, None)


@pytest.mark.parametrize(
    "observed_values,expected_values",
    [
        ([float("nan"), 2, 3], [1, float("nan"), 3]),
        ([float("nan"), 2], [1, 2]),
        ([1, 2], [float("nan"), 2]),
    ],
    ids=["different-positions", "observed-only", "expected-only"],
)
def test_tensor_comparison_allow_nan_requires_matching_positions(observed_values, expected_values):
    observed = torch.tensor(observed_values, dtype=torch.float64, device="cpu")
    expected = torch.tensor(expected_values, dtype=torch.float64, device="cpu")
    result = tensor_comparison(observed, expected, allow_nan=True)
    assert_flags(result, valid=False)


def test_tensor_comparison_matching_nan_and_finite_difference_remains_valid():
    observed = torch.tensor([1, float("nan"), 3], dtype=torch.float64, device="cpu")
    expected = torch.tensor([1, float("nan"), 4], dtype=torch.float64, device="cpu")
    result = tensor_comparison(observed, expected, allow_nan=True)
    assert_flags(result)
    assert_errors(result, 1, 0.5, math.sqrt(0.5))


def test_tensor_comparison_distinguishes_nan_payload_bytes():
    observed = torch.tensor([0x7FC00001], dtype=torch.int32, device="cpu").view(torch.float32)
    expected = torch.tensor([0x7FC00002], dtype=torch.int32, device="cpu").view(torch.float32)
    assert torch.isnan(observed).all() and torch.isnan(expected).all()
    result = tensor_comparison(observed, expected, allow_nan=True)
    assert_flags(result, numeric=True)
    assert_errors(result, None, None, None)


@pytest.mark.parametrize("value", [float("inf"), -float("inf")], ids=["positive", "negative"])
@pytest.mark.parametrize("allow_nan", [False, True])
def test_tensor_comparison_infinity_is_invalid_even_when_identical(value, allow_nan):
    expected = torch.tensor([value, 1, -1], dtype=torch.float64, device="cpu")
    result = tensor_comparison(expected.clone(), expected, allow_nan=allow_nan)
    assert_flags(result, bitwise=True, numeric=True, valid=False)
    assert_errors(result, 0, 0, 0)


def test_tensor_comparison_all_infinite_values_have_no_finite_errors():
    expected = torch.tensor([float("inf"), -float("inf")], device="cpu")
    result = tensor_comparison(expected.clone(), expected, allow_nan=True)
    assert_flags(result, bitwise=True, numeric=True, valid=False)
    assert_errors(result, None, None, None)


def test_tensor_comparison_empty_tensors_have_no_finite_errors():
    expected = torch.empty((0, 3), dtype=torch.float32, device="cpu")
    result = tensor_comparison(expected.clone(), expected)
    assert_flags(result, bitwise=True, numeric=True)
    assert_errors(result, None, None, None)
    assert result["difference_count"] == 0


@pytest.mark.parametrize(
    "observed_shape,expected_shape",
    [((2, 1), (2, 2)), ((4,), (2, 2)), ((), (1,))],
    ids=["broadcastable", "same-element-count", "scalar-versus-vector"],
)
def test_tensor_comparison_shape_mismatch_does_not_broadcast(observed_shape, expected_shape):
    observed = torch.ones(observed_shape, dtype=torch.float32, device="cpu")
    expected = torch.ones(expected_shape, dtype=torch.float32, device="cpu")
    result = tensor_comparison(observed, expected)
    assert_flags(result, shape=False, valid=False)
    assert_errors(result, None, None, None)
    assert result["difference_count"] is None


@pytest.mark.parametrize("observed_dtype,expected_dtype", [
    (torch.float32, torch.float64),
    (torch.float16, torch.bfloat16),
    (torch.int32, torch.int64),
])
def test_tensor_comparison_dtype_mismatch_is_invalid(observed_dtype, expected_dtype):
    observed = torch.zeros(2, dtype=observed_dtype, device="cpu")
    expected = torch.zeros(2, dtype=expected_dtype, device="cpu")
    result = tensor_comparison(observed, expected)
    assert_flags(result, dtype=False, valid=False)


def test_tensor_comparison_signed_zero_is_numeric_but_not_bitwise_equal():
    observed = torch.tensor([-0.0, 1.0, 0.0], dtype=torch.float32, device="cpu")
    expected = torch.tensor([0.0, 1.0, -0.0], dtype=torch.float32, device="cpu")
    result = tensor_comparison(observed, expected)
    assert_flags(result, numeric=True)
    assert_errors(result, 0, 0, 0)
    assert result["difference_count"] == 0


@pytest.mark.parametrize("reverse", [False, True], ids=["observed-strided", "expected-strided"])
@pytest.mark.parametrize("delta", [0, 2], ids=["equal", "different"])
def test_tensor_comparison_noncontiguous_views_compare_logical_elements(reverse, delta):
    storage = torch.arange(30, dtype=torch.float64, device="cpu").reshape(5, 6)
    observed = storage[1:5, 1::2].t()
    expected = observed.contiguous()
    assert not observed.is_contiguous()
    assert observed.storage_offset() > 0
    observed[0, 0] += delta
    if reverse:
        observed, expected = expected, observed
    result = tensor_comparison(observed, expected)
    assert_flags(result, bitwise=delta == 0, numeric=delta == 0)
    assert_errors(result, delta, delta / 12, delta / math.sqrt(12))
    assert result["difference_count"] == (0 if delta == 0 else 1)


@pytest.fixture
def bound_file(tmp_path):
    path = tmp_path / "synthetic-input.bin"
    contents = b"synthetic-rgb-input\x00\x01\xff"
    path.write_bytes(contents)
    entry = {
        "path": str(path),
        "sha256": hashlib.sha256(contents).hexdigest(),
        "bytes": len(contents),
    }
    return path, contents, entry


def test_verify_bound_returns_path_for_matching_sha256_and_size(bound_file):
    path, _, entry = bound_file
    result = verify_bound(entry)
    assert isinstance(result, Path)
    assert result == path


def test_verify_bound_rejects_content_drift_with_unchanged_size(bound_file):
    path, contents, entry = bound_file
    path.write_bytes(b"X" + contents[1:])
    assert path.stat().st_size == entry["bytes"]
    with pytest.raises(ValueError):
        verify_bound(entry)


@pytest.mark.parametrize("append", [False, True], ids=["truncated", "appended"])
def test_verify_bound_rejects_size_drift_even_when_sha256_matches(bound_file, append):
    path, contents, entry = bound_file
    changed = contents + b"X" if append else contents[:-1]
    path.write_bytes(changed)
    entry["sha256"] = hashlib.sha256(changed).hexdigest()
    with pytest.raises(ValueError):
        verify_bound(entry)


def test_write_new_json_round_trips_payload(tmp_path):
    path = tmp_path / "replay.json"
    payload = {"question": "图中有什么？", "row_index": 0, "rows": [0, 1], "wavelength": None}
    assert write_new_json(path, payload) is None
    assert json.loads(path.read_text(encoding="utf-8")) == payload


@pytest.mark.parametrize("contents", [b"", b"existing bytes\x00\xff"], ids=["empty", "nonempty"])
def test_write_new_json_exclusive_write_preserves_existing_file(tmp_path, contents):
    path = tmp_path / "existing.json"
    path.write_bytes(contents)
    with pytest.raises(FileExistsError):
        write_new_json(path, {"replacement": True})
    assert path.read_bytes() == contents


@pytest.mark.parametrize("payload", [
    pytest.param(float("nan"), id="root-nan"),
    pytest.param({"wavelength": [[float("nan")]]}, id="nested-nan"),
    pytest.param({"value": float("inf")}, id="positive-infinity"),
    pytest.param({"value": -float("inf")}, id="negative-infinity"),
])
def test_write_new_json_rejects_nonfinite_json_numbers(tmp_path, payload):
    with pytest.raises(ValueError):
        write_new_json(tmp_path / "nonfinite.json", payload)

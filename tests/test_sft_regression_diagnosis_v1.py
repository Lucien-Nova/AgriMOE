from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from scripts import diagnose_agrimoe_sft_regression_v1 as d


def ref(sample_id, answer="healthy"):
    return {
        "sample_id": sample_id,
        "dataset": "plantexpertvqa",
        "task_category": "1",
        "answer_mode": "short",
        "reference": answer,
        "options": [],
        "valid_letters": [],
    }


def trace(size):
    return [
        {"kind": "gen", "arm": arm, "position": i, "lm": 1} for arm in d.ARMS for i in range(size)
    ]


def test_paired_transitions_and_lexical_flags_do_not_claim_semantics():
    refs = [ref("first"), ref("second"), ref("third", "leaf rust")]
    predictions = {
        "baseline": [{"sample_id": x["sample_id"], "prediction": x["reference"]} for x in refs],
        "uniform": [
            {"sample_id": "first", "prediction": "not healthy"},
            {"sample_id": "second", "prediction": "diseased"},
            {"sample_id": "third", "prediction": "leaf"},
        ],
    }
    result = d.paired_diagnosis(refs, predictions, trace(3))["plantexpertvqa::1"]
    assert result["exact_transitions"] == {"correct_to_wrong": 3}
    assert result["lost_exact_lexical_categories"] == {
        "reference_span_with_extra_tokens": 1,
        "other_mismatch": 1,
        "reference_prefix_only": 1,
    }
    assert result["baseline"]["primary"] == 1
    assert result["uniform"]["primary"] == 0
    assert "semantic_correct" not in str(result)


@pytest.mark.parametrize("mutation", ["swapped", "duplicate", "trace_position", "trace_cap"])
def test_alignment_and_generation_evidence_are_required(mutation):
    refs = [ref("first"), ref("second")]
    predictions = {
        a: [{"sample_id": x["sample_id"], "prediction": "healthy"} for x in refs] for a in d.ARMS
    }
    calls = trace(2)
    if mutation == "swapped":
        predictions["uniform"].reverse()
    elif mutation == "duplicate":
        refs[1]["sample_id"] = "first"
    elif mutation == "trace_position":
        calls[0]["position"] = 1
    else:
        calls[0]["lm"] = 97
    with pytest.raises(ValueError):
        d.paired_diagnosis(refs, predictions, calls)


def test_normalization_empty_and_repeat_flags():
    assert d.lexical_error("The Healthy.", "healthy") == "exact"
    assert d.lexical_error("!!!", "healthy") == "empty"
    assert d.lexical_error("leaf rust", "rust leaf") == "other_mismatch"
    assert d.repeated_trigram("leaf rust observed leaf rust observed")
    assert not d.repeated_trigram("leaf rust observed")


def test_pinned_input_refuses_tampering(tmp_path):
    path = tmp_path / "evidence.json"
    path.write_text("{}")
    spec = {"path": str(path), "sha256": d.digest(path)}
    assert d.checked(spec) == path
    path.write_text("[]")
    with pytest.raises(ValueError, match="hash mismatch"):
        d.checked(spec)


@pytest.mark.parametrize("mutation", ["scope", "seeds", "output", "gpu"])
def test_cpu_only_scope(mutation, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    config = {
        "experiment_id": d.TRIAL,
        "scope": copy.deepcopy(d.SCOPE),
        "runs": [{"seed": s} for s in (20261052, 20261053, 20261054)],
        "output_dir": "outputs/" + d.TRIAL,
    }
    d.validate(config)
    if mutation == "scope":
        config["scope"]["model_forwards"] = 1
    elif mutation == "seeds":
        config["runs"].pop()
    elif mutation == "output":
        config["output_dir"] = "../old"
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    with pytest.raises(ValueError):
        d.validate(config)


class Tokenizer:
    eos_token_id = 99

    def encode(self, text, **kwargs):
        return [7]


def training_evidence():
    samples = [
        SimpleNamespace(
            answer="healthy",
            stage2=SimpleNamespace(
                sample_id=f"plantexpertvqa::{i}", semantics=SimpleNamespace(task_id=1)
            ),
        )
        for i in range(8192)
    ]
    plans = [list(range(i * 32, (i + 1) * 32)) for i in range(256)]
    receipts = [
        {
            "position": i,
            "sample_id": s.stage2.sample_id,
            "answer_token_ids": [7, 99],
            "ce": 1.0,
            "auxiliary": 0.5,
            "total": 1.05,
        }
        for i, s in enumerate(samples)
    ]
    reports = [{"grad_norm_before_clip": 2.0, "grad_norm_after_clip": 1.0} for _ in plans]
    return samples, plans, receipts, reports


def test_train_exposure_and_eos_accounting():
    result = d.training_diagnosis(*training_evidence(), Tokenizer())
    q = result["by_task"]["plantexpertvqa::1"]
    assert q["exposure_count"] == q["original_target_and_eos_verified"] == 8192
    assert q["pool_largest_answer_share"] == 1
    assert result["steps_clipped"] == 256


@pytest.mark.parametrize("mutation", ["target", "identity", "duplicate", "nonfinite", "loss"])
def test_train_receipts_fail_closed(mutation):
    samples, plans, receipts, reports = training_evidence()
    if mutation == "target":
        receipts[0]["answer_token_ids"] = [7]
    elif mutation == "identity":
        receipts[0]["sample_id"] = "other"
    elif mutation == "duplicate":
        plans[0][0] = plans[0][1]
    elif mutation == "nonfinite":
        receipts[0]["ce"] = float("nan")
    else:
        receipts[0]["total"] = 1.5
    with pytest.raises(ValueError):
        d.training_diagnosis(samples, plans, receipts, reports, Tokenizer())

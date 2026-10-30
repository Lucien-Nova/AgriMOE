from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
import torch

from scripts import evaluate_agrimoe_test_pilot_v1 as r

CONFIG = (
    Path(__file__).resolve().parents[1] / "configs/development/agrimoe_test_pilot_20261030_v1.json"
)


def records():
    return [
        {"dataset": d, "split": "test", "question_id": f"{task}_{i}", "task_category": task}
        for d, task, n in [
            ("CDDM", "diagnosis", 8),
            ("PlantExpertVQA", "a", 20),
            ("PlantExpertVQA", "b", 10),
            ("PlantExpertVQA", "c", 2),
        ]
        for i in range(n)
    ]


def test_full_cddm_proportional_plant_selection_is_deterministic():
    rows = records()
    idx, strata = r.select_indices(rows, {"CDDM": 8, "PlantExpertVQA": 8})
    assert idx == r.select_indices(rows, {"CDDM": 8, "PlantExpertVQA": 8})[0]
    assert len(idx) == 16 and idx[:8] == list(range(8))
    assert strata["PlantExpertVQA"] == {"a": 5, "b": 3, "c": 0}
    assert Counter(rows[i]["dataset"] for i in idx) == {"CDDM": 8, "PlantExpertVQA": 8}
    for row in rows:
        row.update(reference="must not influence selection", prediction="ignored")
    assert r.select_indices(rows, {"CDDM": 8, "PlantExpertVQA": 8})[0] == idx
    assert r.select_indices(rows, {"CDDM": 8, "PlantExpertVQA": 8}, seed=4)[0] != idx


@pytest.mark.parametrize("mode", ["duplicate", "insufficient"])
def test_invalid_population_rejected(mode):
    rows = records()
    if mode == "duplicate":
        rows.append(dict(rows[0]))
    with pytest.raises(ValueError):
        r.select_indices(rows, {"CDDM": 99 if mode == "insufficient" else 8, "PlantExpertVQA": 8})


def test_inference_keeps_cached_prompt_and_visual_but_removes_supervision():
    from agrimoe.data import AgriculturalSemantics, Stage2Sample, VisionLanguageSample

    stage = Stage2Sample(
        "synthetic",
        torch.ones(2, 4),
        torch.zeros(2, dtype=torch.long),
        AgriculturalSemantics(task_id=3, task_description="observable task"),
    )
    sample = VisionLanguageSample(stage, "Already formatted prompt", "private answer", "short")
    clean = r.inference_sample(sample)
    assert clean.answer == "__INFERENCE_ONLY__" and sample.answer == "private answer"
    assert clean.question == sample.question
    assert clean.stage2.visual_tokens is sample.stage2.visual_tokens
    assert clean.stage2.semantics.task_id == 3


@pytest.mark.parametrize("mutation", ["scope", "training", "seed", "minimum", "path"])
def test_registration_rejects_scope_drift(mutation):
    c = r.d.read(CONFIG)
    if mutation == "scope":
        c["sample_counts"]["CDDM"] = 100
    elif mutation == "training":
        c["budget"]["optimizer_updates"] = 1
    elif mutation == "seed":
        c["seed"] = 20261054
    elif mutation == "minimum":
        c["generation"]["min_new_tokens"] = 2
    else:
        c["output_dir"] = "../elsewhere"
    with pytest.raises(ValueError):
        r.validate(c)


def test_unauthorized_execution_rejected():
    c = r.d.read(CONFIG)
    c.update(execution_enabled=False, approved_by_user=False)
    with pytest.raises(ValueError, match="not authorized"):
        r.validate(c, True)


def test_preparation_hash_tamper_rejected(tmp_path):
    c = r.d.read(CONFIG)
    config = tmp_path / "config.json"
    r.d.write(config, c)
    for name in r.PREPARED:
        (tmp_path / name).write_bytes(config.read_bytes() if name == "registration.json" else b"x")
    r.d.write(tmp_path / "preparation_seal.json", {n: r.d.digest(tmp_path / n) for n in r.PREPARED})
    r.verify_prepared(c, config, tmp_path)
    (tmp_path / "private_samples.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="evidence changed"):
        r.verify_prepared(c, config, tmp_path)


def test_failed_receipt_blocks_loading_answers_and_scoring(tmp_path, monkeypatch):
    c = r.d.read(CONFIG)
    out = tmp_path / "pilot"
    (out / "run").mkdir(parents=True)
    r.d.write(out / "run/completion_receipt.json", {})
    r.d.write(out / "run/failure.json", {"synthetic": True})
    monkeypatch.setattr(r, "validate", lambda *args: out)
    monkeypatch.setattr(r, "verify_prepared", lambda *args: None)
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("Read before receipt gate"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(ValueError, match="Completion receipt"):
        r.audit(c, tmp_path / "config.json")

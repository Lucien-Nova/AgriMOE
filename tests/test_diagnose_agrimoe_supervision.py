from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

import importlib.util

_MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "diagnose_agrimoe_supervision.py"
_spec = importlib.util.spec_from_file_location("agrimoe_supervision_entry", _MODULE_PATH)
_module = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_module)
DATASETS = _module.DATASETS
pair_key = _module.pair_key
select_samples = _module.select_samples
validate_config = _module.validate_config


@dataclass
class Semantics:
    task_id: int


@dataclass
class Stage:
    sample_id: str
    pair_id: str
    semantics: Semantics
    visual_tokens: torch.Tensor


@dataclass
class Sample:
    stage2: Stage
    question: str
    answer: str


def sample(dataset: str, task: int, index: int, answer: str = "healthy") -> Sample:
    prefix = "cddm::" if dataset == "CDDM" else "plantexpertvqa::"
    return Sample(Stage(prefix + str(index) + "-" + str(task), str(index) + "-" + str(task), Semantics(task), torch.ones(2, 3)), "what?", answer)


def config(tmp_path: Path) -> dict:
    # Validation tests only need the shape; artifact verification is intentionally tested
    # by the production code, not bypassed here.
    digest = "0" * 64
    inputs = {k: {"path": str(tmp_path / k), "sha256": digest} for k in (
        "cache", "parent", "run_config", "vocabulary", "query_config", "moe_config")}
    for value in inputs.values():
        Path(value["path"]).write_bytes(b"")
    science = tmp_path / "science.json"; science.write_text("{}")
    import hashlib
    science_sha = hashlib.sha256(science.read_bytes()).hexdigest()
    return {
        "schema": "agrimoe.stage1_supervision.v1", "seed": 1,
        "science_registration": {"path": str(science), "sha256": science_sha},
        "inputs": inputs, "qwen_model": str(tmp_path.resolve()),
        "selection": {"per_dataset": {"CDDM": 16, "PlantExpertVQA": 16}, "answer_tokens": 48, "seed": 1},
        "training": {"updates": 64, "micro_batch": 2, "accumulation": 4,
                      "learning_rates": {"bridge": 1e-4, "lora": 1e-4, "moe": 1e-4},
                      "auxiliary_weight": 0, "router_noise": 0},
        "evaluation": {"max_new_tokens": 96, "thresholds": {"language_loss_relative_drop": .5, "final_micro_token_f1": .8}},
        "output_dir": str((tmp_path / "out").resolve()),
    }


def test_selection_is_namespaced_and_task_round_robin():
    values = [sample(d, t, i, "yes" if i % 3 else "a longer answer")
              for d in DATASETS for t in range(6) for i in range(4)]
    selected, audit = select_samples(values, seed=7, per_dataset={"CDDM": 16, "PlantExpertVQA": 16}, answer_tokens=48)
    assert len(selected) == 32
    assert len({pair_key(x) for x in selected}) == 32
    assert audit["selected_by_dataset"] == {"CDDM": 16, "PlantExpertVQA": 16}
    assert set(audit["available_by_task"]["CDDM"]) == {str(i) for i in range(6)}


def test_selection_rejects_nonfinite_visuals():
    values = [sample(d, t, i) for d in DATASETS for t in range(6) for i in range(4)]
    values = values[9:]
    with pytest.raises(ValueError, match="capacity"):
        select_samples(values, seed=1, per_dataset={"CDDM": 16, "PlantExpertVQA": 16}, answer_tokens=48)


def test_schema_is_strict(tmp_path: Path):
    bad = config(tmp_path)
    import hashlib
    for value in bad["inputs"].values():
        value["sha256"] = hashlib.sha256(Path(value["path"]).read_bytes()).hexdigest()
    bad["training"]["updates"] = 63
    with pytest.raises(ValueError, match="fixed Stage-1 budget"):
        validate_config(bad, mode="prepare")


def test_cli_mocked_run_dispatches_end_to_end(tmp_path: Path, monkeypatch):
    cfg = config(tmp_path)
    import json
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    called = []
    monkeypatch.setattr(_module, "run", lambda value: called.append(value) or tmp_path)
    assert _module.main(["--config", str(path), "--mode", "run"]) == 0
    assert called and called[0]["schema"] == "agrimoe.stage1_supervision.v1"

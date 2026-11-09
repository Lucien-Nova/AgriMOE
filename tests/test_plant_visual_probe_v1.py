from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from dataclasses import dataclass

import pytest
import torch

from scripts import agrimoe_plant_visual_probe_v1 as p


@pytest.fixture
def config():
    config = p.d.read(p.ROOT / "configs/development" / (p.TRIAL + ".json"))
    config.update(execution_enabled=False, approved_by_user=False, authorization_reference=None)
    return config


def test_closed_registration_stops_before_asset_or_gpu_access(config, monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("closed run attempted asset or device access")

    monkeypatch.setattr(p, "inputs", forbidden)
    monkeypatch.setattr(p, "source_sha", forbidden)
    with pytest.raises(ValueError, match="authorization"):
        p.launch(config, tmp_path / "config.json")


@pytest.mark.parametrize(
    "field,value",
    [
        ("optimizer_updates", 1),
        ("backward_calls", True),
        ("generation_requests", 3472),
        ("teacher_lm_forwards", 3472),
        ("seconds_per_worker", 7201),
        ("total_gpu_seconds", 43201),
        ("automatic_retries", 1),
        ("automatic_next_stage", True),
    ],
)
def test_budget_expansion_is_rejected(config, field, value):
    config["budget"][field] = value
    with pytest.raises(ValueError):
        p.validate(config)


@pytest.mark.parametrize(
    "field,value",
    [
        ("min_new_tokens", 2),
        ("max_new_tokens", 97),
        ("do_sample", True),
        ("batch_size", True),
    ],
)
def test_decoding_drift_is_rejected(config, field, value):
    config["generation"][field] = value
    with pytest.raises(ValueError):
        p.validate(config)


def test_scope_device_and_visibility_contracts(config):
    p.validate(config)
    for key, value in [("test_access", True), ("native_access", True), ("train_updates", True)]:
        broken = deepcopy(config)
        broken["scope"][key] = value
        with pytest.raises(ValueError):
            p.validate(broken)
    config["resource"]["gpu_uuids"]["5"] = config["resource"]["gpu_uuids"]["0"]
    with pytest.raises(ValueError):
        p.validate(config)


def metadata():
    return [
        {
            "position": t * 3 + i,
            "task": t,
            "sample_id": f"synthetic-{t}-{i}",
            "visual_sha256": f"visual-{t}-{i}",
        }
        for t in range(6)
        for i in range(3)
    ]


def test_donors_are_task_local_bijections_with_distinct_visuals():
    rows = metadata()
    donors = p.donor_plan(rows)
    assert donors == p.donor_plan(list(reversed(rows)))
    assert sorted(donors.values()) == list(range(18))
    for row in rows:
        donor = rows[donors[row["position"]]]
        assert row["task"] == donor["task"]
        assert row["visual_sha256"] != donor["visual_sha256"]


def test_impossible_visual_derangement_fails_closed():
    rows = metadata()
    for row in rows[:3]:
        row["visual_sha256"] = "identical"
    with pytest.raises(ValueError, match="derangement"):
        p.donor_plan(rows)


@dataclass(frozen=True)
class Visual:
    visual_tokens: torch.Tensor
    modality_ids: torch.Tensor
    token_type_ids: torch.Tensor | None
    token_wavelengths: torch.Tensor | None
    semantics: str
    text_embedding: str


@dataclass(frozen=True)
class Sample:
    stage2: Visual
    answer: str
    question: str


def sample(value, length=2):
    return Sample(
        Visual(
            torch.full((length, 3), float(value)),
            torch.zeros(length, dtype=torch.long),
            None,
            None,
            f"semantic-{value}",
            f"text-{value}",
        ),
        f"answer-{value}",
        f"question-{value}",
    )


def test_interventions_preserve_receiver_text_labels_and_semantics():
    receiver, donor = sample(1), sample(2, length=3)
    assert p.condition_sample(receiver, donor, "correct") is receiver
    wrong = p.condition_sample(receiver, donor, "wrong_visual")
    zero = p.condition_sample(receiver, donor, "zero_visual")
    assert torch.equal(wrong.stage2.visual_tokens, donor.stage2.visual_tokens)
    assert wrong.stage2.visual_tokens.shape[0] == 3
    for result in (zero, wrong):
        assert result.answer == receiver.answer and result.question == receiver.question
        assert result.stage2.semantics == receiver.stage2.semantics
        assert result.stage2.text_embedding == receiver.stage2.text_embedding
    assert not zero.stage2.visual_tokens.any()
    assert zero.stage2.visual_tokens.shape == receiver.stage2.visual_tokens.shape
    assert torch.all(receiver.stage2.visual_tokens == 1)
    with pytest.raises(ValueError):
        p.condition_sample(receiver, donor, "unknown")


def test_seal_checks_bytes_members_and_path_escape(tmp_path):
    (tmp_path / "data.json").write_text("{}")
    seal = {"data.json": p.d.digest(tmp_path / "data.json")}
    (tmp_path / "seal.json").write_text(json.dumps(seal))
    p.verify_seal(tmp_path, "seal.json", {"data.json"})
    with pytest.raises(ValueError, match="members"):
        p.verify_seal(tmp_path, "seal.json", {"other.json"})
    (tmp_path / "data.json").write_text('{"changed":true}')
    with pytest.raises(ValueError, match="drift"):
        p.verify_seal(tmp_path, "seal.json")
    (tmp_path / "seal.json").write_text(json.dumps({"../escaped": "a" * 64}))
    with pytest.raises(ValueError, match="escape"):
        p.verify_seal(tmp_path, "seal.json")


def trace():
    return [
        {
            "condition": c,
            "position": i,
            "kind": kind,
            "arm": "0",
            "stage2": 1,
            "lm": 4 if kind == "gen" else 1,
        }
        for c in p.CONDITIONS
        for i in (2, 3)
        for kind in ("gen", "probe")
    ]


@pytest.mark.parametrize(
    "field,value", [("stage2", True), ("lm", 97), ("position", 99), ("arm", "1"), ("kind", "train")]
)
def test_trace_refuses_identity_budget_and_mode_drift(field, value):
    rows = trace()
    p.trace_check(rows, [2, 3], 0)
    rows[0][field] = value
    with pytest.raises(ValueError):
        p.trace_check(rows, [2, 3], 0)


def test_trace_rejects_missing_teacher_and_teacher_extra_forward():
    rows = trace()
    with pytest.raises(ValueError):
        p.trace_check(rows[:-1], [2, 3], 0)
    rows[1]["lm"] = 2
    with pytest.raises(ValueError):
        p.trace_check(rows, [2, 3], 0)


def test_aggregate_omits_raw_rows_and_keeps_task_nll_separate():
    refs = [
        {
            "sample_id": "synthetic",
            "dataset": "plant",
            "task_category": "1",
            "answer_mode": "short",
            "reference": "synthetic",
        }
    ]
    preds = {
        c: [{"sample_id": "synthetic", "prediction": "synthetic", "ce": 2.0}] for c in p.CONDITIONS
    }
    result = p.summarize(refs, preds)
    for c in p.CONDITIONS:
        assert result[c]["scores"]["micro"]["token_f1"] == 1
        assert result[c]["sample_mean_answer_nll_by_task"] == {"1": 2.0}
        assert "per_sample" not in result[c]["scores"]
    preds["wrong_visual"][0]["sample_id"] = "changed"
    with pytest.raises(ValueError, match="identities"):
        p.summarize(refs, preds)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0])
def test_summary_refuses_invalid_nll(value):
    refs = [{"sample_id": "synthetic"}]
    preds = {c: [{"sample_id": "synthetic", "ce": value}] for c in p.CONDITIONS}
    with pytest.raises(ValueError, match="NLL"):
        p.summarize(refs, preds)


def test_stopper_terminates_only_owned_process_group():
    owned = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
    )
    unrelated = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
    )
    try:
        p.stop_owned([owned])
        assert owned.poll() is not None
        assert unrelated.poll() is None
    finally:
        p.stop_owned([owned, unrelated])


def test_partial_spawn_failure_stops_started_children_and_retains_failure(
    config, monkeypatch, tmp_path
):
    from scripts import tune_agrimoe_regularizer_lifecycle_v1 as resource

    output = tmp_path / "run"
    plan = tmp_path / "plan.json"
    plan.write_text("{}")
    config["controller_plan"] = str(plan)
    config["controller_root"] = str(tmp_path)
    monkeypatch.setattr(p, "authorize", lambda *args: None)
    monkeypatch.setattr(p, "validate", lambda *args: output)
    monkeypatch.setattr(p, "inputs", lambda *args: None)
    monkeypatch.setattr(p, "source_sha", lambda: "a" * 64)
    monkeypatch.setattr(resource, "check_gpu_resource", lambda *args: None)
    monkeypatch.setattr(
        p.subprocess, "check_output", lambda args, **kwargs: "" if "status" in args else "synthetic"
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    original_popen = subprocess.Popen
    children = []

    def spawn(*args, **kwargs):
        if len(children) == 2:
            raise OSError("synthetic third-worker startup failure")
        child = original_popen(
            [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
        )
        children.append(child)
        return child

    monkeypatch.setattr(p.subprocess, "Popen", spawn)
    try:
        with pytest.raises(OSError, match="third-worker"):
            p.launch(config, config_path)
        assert len(children) == 2 and all(child.poll() is not None for child in children)
        failure = json.loads((output / "failure.json").read_text())
        assert failure["automatic_retry"] is False
        assert failure["valid_performance_metrics"] is False
        assert not (output / "measurement_seal.json").exists()
        assert not (output / "audit_summary.json").exists()
    finally:
        p.stop_owned(children)


def test_five_worker_partition_covers_all_six_tasks_once_in_original_order():
    rows = metadata()
    shards = [p.selected_metadata(rows, shard) for shard in range(len(p.GPU_UUIDS))]
    assert len(shards) == 5
    assert [len(x) for x in shards] == [6, 3, 3, 3, 3]
    assert sorted(row["position"] for shard in shards for row in shard) == list(range(18))
    assert all(
        [row["position"] for row in shard] == sorted(row["position"] for row in shard)
        for shard in shards
    )
    assert len(set(p.GPU_UUIDS.values())) == 5
    assert p.BUDGET["total_gpu_seconds"] == len(p.GPU_UUIDS) * p.BUDGET["seconds_per_worker"]
    assert "GPU-cda6fe81-63da-c256-362d-226bd355b6e1" not in p.GPU_UUIDS.values()


def test_task_partition_cannot_silently_drop_or_duplicate_a_task(config):
    config["task_groups"]["0"] = [0]
    with pytest.raises(ValueError, match="partition"):
        p.validate(config)

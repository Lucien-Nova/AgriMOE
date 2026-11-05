import json
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from agrimoe.data import AgriculturalSemantics
from agrimoe.data.stage2 import Stage2Sample
from agrimoe.data.vision_language import VisionLanguageSample
from agrimoe.evaluation.formal_vlm import build_formal_prompt
from scripts import agrimoe_deterministic_update_v1 as deterministic
from scripts import agrimoe_lora_scale_data_v1 as data
from scripts import agrimoe_replay_evidence_v2 as evidence
from scripts import run_agrimoe_lora_scale_v1 as controller
from scripts import train_agrimoe_lora_scale_v1 as worker


@pytest.fixture
def config():
    c = worker.d.read(
        worker.ROOT / "configs/development/agrimoe_lora_data_scale_20261105_gpu01_v1.json"
    )
    c.update(
        execution_enabled=True,
        source_tree_sha256="a" * 64,
        prepared_data={"path": "/tmp/synthetic-ready", "sha256": "b" * 64},
    )
    return c


@pytest.mark.parametrize("field", ["gpu", "cap", "train", "generation", "retry", "test", "enabled"])
def test_registration_refuses_science_or_resource_drift(config, field):
    worker.validate(config, True)
    if field == "gpu":
        config["resource"]["gpu_uuids"]["control"] = worker.GPU_UUIDS["candidate"]
    elif field == "cap":
        config["resource"]["allocator_cap_bytes"] += 1
    elif field == "train":
        config["training"]["lr"] *= 10
    elif field == "generation":
        config["generation"]["min_new_tokens"] = 2
    elif field == "retry":
        config["budget"]["automatic_retries"] = 1
    elif field == "test":
        config["scope"]["test_access"] = True
    else:
        config["execution_enabled"] = False
    with pytest.raises(ValueError):
        worker.validate(config, True)


def sample(qid="q", task=0):
    return VisionLanguageSample(
        Stage2Sample(
            qid,
            torch.ones(2, 3),
            torch.zeros(2, dtype=torch.long),
            AgriculturalSemantics(task_id=task, task_description="visual description"),
        ),
        build_formal_prompt("What is visible?", answer_mode="generation").user,
        "Original complete answer.",
    )


def row():
    return {
        "question_id": "q",
        "question": "What is visible?",
        "answer": "Original complete answer.",
        "answer_mode": "generation",
        "task_id": 0,
    }


def test_cache_adaptation_restores_raw_question_without_changing_answer_or_visual():
    original = sample()
    adapted = data.adapt(original, row(), "visual description")
    assert adapted.question == row()["question"]
    assert adapted.answer == original.answer
    assert adapted.stage2.sample_id == "plantexpertvqa::q"
    assert adapted.stage2.visual_tokens is original.stage2.visual_tokens
    assert (
        build_formal_prompt(adapted.question, answer_mode=adapted.answer_mode).user
        == original.question
    )


@pytest.mark.parametrize("field", ["question", "answer", "task_id"])
def test_cache_adaptation_refuses_wrong_original_contract(field):
    wrong = row()
    wrong[field] = 2 if field == "task_id" else "unexpected"
    with pytest.raises(ValueError, match="contract differs"):
        data.adapt(sample(), wrong, "visual description")


def test_full_schedule_matches_source_task_slots_cddm_and_remainder():
    records = [{"source": "cddm", "task": i % 6} for i in range(11999)]
    records += [{"source": "plantexpertvqa", "task": i % 6} for i in range(12000)]
    for task, count in data.proposal.TASK_COUNTS.items():
        records += [
            {"source": "plantexpertvqa", "task": task, "chunk": str(i // 100)} for i in range(count)
        ]
    plans = data.matched_plans(records, 23999)
    assert plans == data.matched_plans(records, 23999)
    assert [len(b) for b in plans["candidate"]] == [32] * 2874 + [31]
    assert len({i for batch in plans["candidate"] for i in batch}) == 91999
    assert all(i < 23999 for b in plans["control"] for i in b)
    for control, candidate in zip(plans["control"], plans["candidate"]):
        assert [(records[i]["source"], records[i]["task"]) for i in control] == [
            (records[i]["source"], records[i]["task"]) for i in candidate
        ]
        assert [i for i in control if i < 11999] == [i for i in candidate if i < 11999]


def baseline_files(out, snapshot, prediction="same"):
    out.mkdir(parents=True, exist_ok=True)
    for name, value in {
        "setup.json": {"initial_full": "original"},
        "baseline_predictions.json": [{"sample_id": "s", "prediction": prediction}],
        "baseline_inputs.json": [{"visual_sha256": "v", "prompt_sha256": "p"}],
        "baseline_runtime.json": {
            "before_model": "original",
            "after_model": "original",
            "before_controls": {},
            "after_controls": {},
            "before_execution": snapshot,
            "after_execution": snapshot,
        },
    }.items():
        evidence.durable_json(out / name, value)
    worker.seal_directory(out, "baseline_seal.json", list(controller.BASELINE_FILES))


@pytest.fixture
def snapshot(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with deterministic.strict_determinism():
        yield evidence.execution_snapshot()


@pytest.mark.parametrize("mismatch", [False, True])
def test_across_gpu_barrier_exact_or_stops_before_training(tmp_path, snapshot, mismatch):
    baseline_files(tmp_path / "control", snapshot)
    baseline_files(tmp_path / "candidate", snapshot, "different" if mismatch else "same")
    inputs = [{"visual_sha256": "v", "prompt_sha256": "p"}]
    if mismatch:
        with pytest.raises(ValueError, match="baseline mismatch"):
            controller.baseline_barrier(tmp_path, {}, "hash", inputs)
    else:
        assert set(
            controller.baseline_barrier(tmp_path, {}, "hash", inputs)["baseline_seals"]
        ) == set(data.ARMS)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lora = nn.Parameter(torch.tensor([1.0]))
        self.frozen = nn.Parameter(torch.tensor([3.0]), requires_grad=False)


class TinyBatch:
    def __init__(self, samples):
        self.stage2 = SimpleNamespace(
            visual_tokens=torch.stack([s.stage2.visual_tokens for s in samples])
        )

    def to(self, device):
        return self


class Counter:
    def __init__(self):
        self.completed = 0

    def begin(self, *args):
        pass

    def end(self):
        self.completed += 1


def test_real_adamw_loop_uses_partial_accumulation_and_durable_checkpoint(
    tmp_path, monkeypatch, snapshot
):
    model = TinyModel()
    before = model.frozen.detach().clone()
    monkeypatch.setattr(worker, "training_batch", lambda samples, collator: TinyBatch(samples))

    def loss(model, batch, answers, auxiliary):
        value = model.lora.square().sum()
        scalar = float(value.detach())
        return value, {
            "answer_token_ids": [[1, 2]],
            "ce": scalar,
            "auxiliary": 0.0,
            "total": scalar,
        }

    monkeypatch.setattr(worker.training, "_ce_loss", loss)
    observed = Counter()
    states = worker.train(
        model,
        ["lora"],
        [sample()],
        [[0, 0], [0]],
        observed,
        "candidate",
        {"spec": {"classes": {}}, "tables": {}},
        tmp_path,
        {"lora": torch.tensor([1.0]), "frozen": before},
        None,
        device="cpu",
    )
    assert observed.completed == 3
    assert torch.equal(model.frozen, before)
    assert float(states["lora"]["step"]) == 2
    reports = [json.loads(x) for x in (tmp_path / "reports.jsonl").read_text().splitlines()]
    assert [r["backward_calls"] for r in reports] == [2, 1]
    assert reports[0]["optimizer_groups"] == worker.strict.optimizer_groups(["lora"])
    saved = torch.load(tmp_path / "checkpoints/update000002.pt", weights_only=False)
    assert saved["completed_updates"] == 2 and saved["data_position"] == 3
    assert saved["automatic_resume"] is False and saved["cuda_rng"] is None
    assert torch.equal(saved["trainable_model"]["lora"], model.lora)
    assert saved["target_receipts_sha256"] == worker.d.digest(tmp_path / "target_receipts.jsonl")


@pytest.mark.parametrize(
    "outcome",
    ["success", "failure", "timeout", "spawn_failure", "baseline_mismatch", "audit_failure"],
)
def test_real_controller_subprocess_completion_and_peer_cancellation(
    tmp_path, monkeypatch, config, snapshot, outcome
):
    root, fixtures = tmp_path / "run", tmp_path / "fixtures"
    for arm in data.ARMS:
        baseline_files(
            fixtures / arm,
            snapshot,
            "different" if outcome == "baseline_mismatch" and arm == "candidate" else "same",
        )
    expected = tmp_path / "expected"
    expected.mkdir()
    evidence.durable_json(
        expected / "generation_inputs.json", [{"visual_sha256": "v", "prompt_sha256": "p"}]
    )
    path = tmp_path / "registration.json"
    worker.d.write(path, config)
    monkeypatch.setattr(worker, "validate", lambda c, ready=False: root)
    monkeypatch.setattr(controller, "preflight", lambda c, p: ({"source": "fixture"}, expected))

    def audited(c, p):
        if outcome == "audit_failure":
            raise RuntimeError("synthetic CPU audit rejection")
        return {"audited": True}

    monkeypatch.setattr(controller, "audit", audited)
    if outcome == "timeout":
        config["budget"]["controller_seconds"] = 0

    def command(path, config_sha, arm):
        if outcome == "spawn_failure" and arm == "candidate":
            return ["/does-not-exist-agrimoe-test"]
        code = """
import hashlib,json,shutil,sys,time
from pathlib import Path
out,fixture,scenario,arm=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4]
if scenario=='failure' and arm=='candidate': sys.exit(7)
for p in fixture.iterdir(): shutil.copyfile(p,out/p.name)
while not (out.parent/'baseline_barrier.json').exists(): time.sleep(.01)
if scenario not in ('success','audit_failure'): time.sleep(30)
seal={'setup.json':hashlib.sha256((out/'setup.json').read_bytes()).hexdigest()}
(out/'measurement_seal.json').write_text(json.dumps(seal))
"""
        return [sys.executable, "-c", code, str(root / arm), str(fixtures / arm), outcome, arm]

    monkeypatch.setattr(controller, "worker_command", command)
    if outcome == "success":
        assert controller.run(config, path) == {"audited": True}
        assert (root / "measurement_seal.json").exists()
        assert (root / "baseline_barrier.json").exists()
    elif outcome == "audit_failure":
        with pytest.raises(RuntimeError, match="synthetic CPU audit rejection"):
            controller.run(config, path)
        assert (root / "audit_failure.json").exists()
        assert (root / "measurement_seal.json").exists()
        assert worker.d.read(root / "supervisor_state.json")["status"] == "CPU_AUDIT_FAILED"
    else:
        with pytest.raises(ValueError, match="Dual workers failed"):
            controller.run(config, path)
        assert (root / "failure.json").exists()
        assert not (root / "measurement_seal.json").exists()
    for arm in data.ARMS:
        receipt = root / arm / "completion_receipt.json"
        if receipt.exists():
            r = worker.d.read(receipt)
            assert r["exit_code"] is not None
            assert r["launcher_succeeded"] is (outcome in ("success", "audit_failure"))


@pytest.mark.parametrize("drift", ["answer", "visual", "loss", "missing", "extra"])
def test_cpu_auditor_rejects_original_target_or_exposure_drift(tmp_path, monkeypatch, drift):
    monkeypatch.setattr(data, "EXPOSURES", 1)
    expected = {
        "sample_id": "train",
        "answer_token_ids": [1, 2],
        "visual_sha256": "v",
        "semantic_target": None,
        "table_sha256": None,
    }
    receipt = {**expected, "position": 0, "ce": 3.0, "auxiliary": 0.0, "total": 3.0}
    (tmp_path / "reports.jsonl").write_text(json.dumps({"micro_losses": [3.0]}) + "\n")
    if drift == "answer":
        receipt["answer_token_ids"] = [8, 2]
    elif drift == "visual":
        receipt["visual_sha256"] = "wrong"
    elif drift == "loss":
        receipt["total"] = 4.0
    text = "" if drift == "missing" else json.dumps(receipt) + "\n"
    if drift == "extra":
        text += json.dumps(receipt) + "\n"
    (tmp_path / "target_receipts.jsonl").write_text(text)
    with pytest.raises(ValueError):
        controller.check_receipts(tmp_path, [{"expected": expected}], [[0]])

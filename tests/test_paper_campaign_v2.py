import copy
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts import agrimoe_paper_campaign_v1 as shared
from scripts import agrimoe_paper_campaign_v2 as recovery
from scripts.train_agrimoe_mean_residual_v1 import Requests


class FakeEvent:
    clock = 0

    def __init__(self, enable_timing):
        self.tick = None

    def record(self):
        FakeEvent.clock += 1
        self.tick = FakeEvent.clock

    def elapsed_time(self, other):
        return float(other.tick - self.tick)


@pytest.mark.parametrize("mode", ["generate", "wrapped", "mixed"])
def test_actual_peft_qwen_generate_and_wrapped_forward_are_timed_once(mode):
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=15,
        pad_token_id=0,
    )
    lm = get_peft_model(
        Qwen2ForCausalLM(config),
        LoraConfig(r=2, lora_alpha=2, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"),
    )
    lm.requires_grad_(False).eval()
    model = SimpleNamespace(
        language_model=lm, stage2_model=torch.nn.Identity(), _suppress_visual_prefix=False
    )
    before = {k: v.detach().clone() for k, v in lm.state_dict().items()}
    with Requests(model) as observed:
        observed.begin("gen", "timer", "correct", 0)
        with shared.lm_timing(model, True, event_factory=FakeEvent) as events, torch.no_grad():
            model.stage2_model(SimpleNamespace(task_ids=torch.ones(1, dtype=torch.long)))
            if mode in ("generate", "mixed"):
                lm.generate(
                    input_ids=torch.tensor([[1, 2]]),
                    attention_mask=torch.ones(1, 2, dtype=torch.long),
                    max_new_tokens=2,
                    min_new_tokens=2,
                    do_sample=False,
                )
            if mode in ("wrapped", "mixed"):
                lm(input_ids=torch.tensor([[1, 2]]), use_cache=False)
        observed.end()
    assert (
        len(events) == observed.records[0]["lm"] == {"generate": 2, "wrapped": 1, "mixed": 3}[mode]
    )
    assert all(a.elapsed_time(b) > 0 for a, b in events)
    assert not lm._forward_pre_hooks and not lm.get_base_model()._forward_pre_hooks
    assert all(torch.equal(before[k], v) for k, v in lm.state_dict().items())


@pytest.fixture
def config():
    c = shared.d.read(shared.ROOT / "configs/development" / (recovery.TRIAL + ".json"))
    c.update(execution_enabled=True, source_tree_sha256="a" * 64)
    return c


@pytest.mark.parametrize("field", ["gate", "source", "cost", "model", "retry"])
def test_recovery_registration_is_new_bounded_and_rejects_drift(config, field):
    recovery.validate(config, True)
    if field == "gate":
        config["efficiency_gate"] = False
    elif field == "source":
        config["baseline_inheritance"]["baseline_seal_sha256"] = "f" * 64
    elif field == "cost":
        config["budget"]["total_gpu_seconds"] += 361
    elif field == "model":
        config["model_freeze"]["sha256"] = "f" * 64
    else:
        config["budget"]["automatic_retries"] = 1
    with pytest.raises(ValueError):
        recovery.validate(config, True)


def test_cumulative_budget_charges_completed_baseline_once_and_discarded_work(config):
    assert config["budget"]["total_gpu_seconds"] + 361 == shared.BUDGET["total_gpu_seconds"]
    failure = shared.d.read(Path(recovery.INHERITANCE["failure_report"]["path"]))
    assert 360 < failure["discarded_worker_wall_seconds"] <= 361
    assert config["budget"]["generation_requests"] == 223380
    assert config["baseline_inheritance"]["discarded_generation_requests_upper_bound"] == 1


def copied_source(config, tmp_path):
    old = Path(config["baseline_inheritance"]["run"])
    target = tmp_path / "source"
    target.mkdir()
    shutil.copytree(old / "dev_correct", target / "dev_correct")
    for name in ("registration.json", "provenance.json"):
        shutil.copyfile(old / name, target / name)
    c = copy.deepcopy(config)
    c["baseline_inheritance"]["run"] = str(target)
    return c, target


def test_inherited_measurement_keeps_original_receipt_and_binds_new_registration(
    config, tmp_path, monkeypatch
):
    c, source = copied_source(config, tmp_path)
    root = tmp_path / "new"
    root.mkdir()
    path = tmp_path / "new-config.json"
    shared.d.write(path, c)
    job = shared.plan_jobs()[0]
    monkeypatch.setattr(
        shared,
        "audit_job",
        lambda c, r, j, receipt: shared.d.read(source / "dev_correct/audit.json"),
    )
    receipt = recovery.inherit_baseline(c, path, root, job)
    original = shared.d.read(source / "dev_correct/receipt.json")
    assert receipt == original
    assert receipt["config_sha256"] != shared.d.digest(path)
    proof = shared.d.read(root / "dev_correct/inheritance.json")
    assert (
        proof["current_registration_sha256"] == shared.d.digest(path)
        and proof["new_model_requests"] == 0
    )
    recovery.verify_inheritance(c, path, root / "dev_correct", receipt)
    forged = {**receipt, "config_sha256": shared.d.digest(path)}
    (root / "dev_correct/receipt.json").write_text(json.dumps(forged))
    with pytest.raises(ValueError, match="original"):
        recovery.verify_inheritance(c, path, root / "dev_correct", forged)


def test_original_baseline_tampering_rejected_before_reuse(config, tmp_path):
    c, source = copied_source(config, tmp_path)
    (source / "dev_correct/private_predictions.jsonl").write_text("[]\n")
    with pytest.raises(ValueError, match="Sealed"):
        recovery.source_baseline(c)


@pytest.mark.parametrize("failure", [False, True])
def test_test_shards_wait_for_real_efficiency_success_and_failure_status_is_terminal(
    config, tmp_path, monkeypatch, failure
):
    import sys

    from scripts import aggregate_agrimoe_paper_campaign_v1 as aggregate
    from scripts import tune_agrimoe_regularizer_lifecycle_v1 as resource

    c = copy.deepcopy(config)
    c.pop("baseline_inheritance")
    root = tmp_path / "run"
    path = tmp_path / "config.json"
    shared.d.write(path, c)
    jobs = [
        {
            "id": i,
            "partition": "dev" if i != "test_00" else "test",
            "condition": "correct",
            "indices": [0],
        }
        for i in ("dev_correct", "efficiency", "test_00")
    ]
    monkeypatch.setattr(shared, "validate", lambda c, ready=False: root)
    monkeypatch.setattr(shared, "preflight", lambda c, path: {"fixture": True})
    monkeypatch.setattr(shared, "prepared", lambda c: (tmp_path, jobs))
    monkeypatch.setattr(
        shared, "audit_job", lambda c, r, j, receipt: {"job": j["id"], "status": "PASS"}
    )

    def clean(c):
        if c["gpu_uuid"] not in [shared.GPU_UUIDS[4], shared.GPU_UUIDS[6]]:
            raise ValueError("occupied")

    monkeypatch.setattr(resource, "check_gpu_resource", clean)
    sleep = shared.time.sleep
    monkeypatch.setattr(shared.time, "sleep", lambda _: sleep(0.01))
    monkeypatch.setattr(aggregate, "aggregate", lambda c, path: None)
    launched = []
    code = """
import hashlib,json,sys
from pathlib import Path
out=Path(sys.argv[1]);fail=sys.argv[2]=='True'
if out.name=='efficiency':
 assert (out.parent/'baseline_barrier.json').exists()
 if fail:raise SystemExit(7)
if out.name=='test_00':assert (out.parent/'efficiency/audit.json').exists()
(out/'marker.json').write_text('{}')
(out/'measurement_seal.json').write_text(json.dumps({'marker.json':hashlib.sha256((out/'marker.json').read_bytes()).hexdigest()}))
"""

    def command(path, job, uuid):
        launched.append(job["id"])
        return [sys.executable, "-c", code, str(root / job["id"]), str(failure)]

    monkeypatch.setattr(shared, "worker_command", command)
    if failure:
        with pytest.raises(ValueError, match="Campaign incomplete"):
            shared.run(c, path)
        assert launched == ["dev_correct", "efficiency"]
        progress = shared.d.read(root / "progress.json")
        assert progress["status"] == "FAILED" and progress["active"] == {}
    else:
        shared.run(c, path)
        assert launched == ["dev_correct", "efficiency", "test_00"]

import copy
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from scripts import aggregate_agrimoe_paper_campaign_v1 as aggregate
from scripts import agrimoe_deterministic_update_v1 as deterministic
from scripts import agrimoe_paper_campaign_v1 as p
from scripts import agrimoe_replay_evidence_v2 as evidence
from scripts import train_agrimoe_lora_scale_v1 as old


@pytest.fixture
def config():
    c = p.d.read(p.ROOT / "configs/development" / (p.TRIAL + ".json"))
    c.update(
        execution_enabled=True,
        source_tree_sha256="a" * 64,
        prepared={"path": "/tmp/paper-ready", "sha256": "b" * 64},
    )
    return c


@pytest.mark.parametrize(
    "field",
    [
        "model",
        "cache",
        "conditions",
        "budget",
        "generation",
        "gpu",
        "test",
        "updates",
        "enabled",
        "parallel",
        "output",
    ],
)
def test_registration_rejects_scope_resource_and_model_drift(config, field):
    p.validate(config, True)
    if field == "model":
        config["model_freeze"]["sha256"] = "f" * 64
    elif field == "cache":
        config["test_cache"]["sha256"] = "f" * 64
    elif field == "conditions":
        config["conditions"].pop()
    elif field == "budget":
        config["budget"]["generation_requests"] += 1
    elif field == "generation":
        config["generation"]["min_new_tokens"] = 2
    elif field == "gpu":
        config["resource"]["require_no_compute_apps"] = False
    elif field == "test":
        config["scope"]["independent_confirmation"] = True
    elif field == "updates":
        config["budget"]["optimizer_updates"] = 1
    elif field == "enabled":
        config["execution_enabled"] = False
    elif field == "parallel":
        config["budget"]["max_concurrent_jobs"] = 4
    else:
        config["output_dir"] = "outputs/other"
    with pytest.raises(ValueError):
        p.validate(config, True)


def test_complete_ledger_has_each_retained_row_once_and_fixed_bounded_dev_conditions():
    jobs = p.plan_jobs()
    assert len(jobs) == 64
    assert jobs[0]["id"] == "dev_correct"
    test = [i for j in jobs if j["partition"] == "test" for i in j["indices"]]
    assert test == list(range(188743))
    assert len({j["id"] for j in jobs}) == 64
    for cond in p.CONDITIONS:
        j = next(j for j in jobs if j["id"] == "dev_" + cond)
        assert j["indices"] == list(range(2283))
    assert [i for j in jobs if j["partition"] == "test" for i in j["indices"]] == list(
        range(188743)
    )
    assert sum(len(j["indices"]) for j in jobs) + 392 == p.BUDGET["generation_requests"] == 223380
    with pytest.raises(ValueError):
        p.plan_jobs(test_count=100)


def test_donor_bijection_and_benchmark_use_only_identity_task_visual_metadata():
    metadata = [
        {"dataset": "d", "task": t, "sample_id": f"{t}/{i}", "visual_sha256": f"{i:064x}"}
        for t in range(4)
        for i in range(40)
    ]
    donors = p.donor_plan(metadata)
    assert set(donors) == set(donors.values()) == set(range(160))
    assert all(i != j and metadata[i]["task"] == metadata[j]["task"] for i, j in donors.items())
    chosen = p.benchmark_indices(metadata)
    assert len(chosen) == 392 and len(set(chosen[8:136])) == 128
    assert chosen[8:136] == chosen[136:264] == chosen[264:392]
    identical = [{**m, "visual_sha256": "a" * 64} for m in metadata]
    with pytest.raises(ValueError, match="derangement"):
        p.donor_plan(identical)


@pytest.mark.parametrize(
    "condition", ["zero_visual", "wrong_visual", "feature_noise", "feature_mask"]
)
def test_visual_changes_preserve_receiver_answers_questions_and_semantics(condition):
    from test_lora_scale_run_v1 import sample

    receiver = sample("receiver", 1)
    donor = sample("donor", 1)
    receiver.stage2.visual_tokens.copy_(torch.arange(6).reshape(2, 3))
    donor.stage2.visual_tokens.fill_(9)
    before = receiver.stage2.visual_tokens.clone()
    changed = p.transform(receiver, condition, donor, index=3)
    assert changed.answer == receiver.answer and changed.question == receiver.question
    assert changed.stage2.semantics is receiver.stage2.semantics
    assert torch.equal(before, receiver.stage2.visual_tokens)
    assert torch.equal(
        changed.stage2.visual_tokens,
        p.transform(receiver, condition, donor, 3).stage2.visual_tokens,
    )
    if condition == "wrong_visual":
        assert torch.equal(changed.stage2.visual_tokens, donor.stage2.visual_tokens)
    elif condition == "zero_visual":
        assert changed.stage2.visual_tokens.eq(0).all()


def tiny_model():
    from test_semantic_moe_revision2 import TinyQwen, make_config

    from agrimoe.models.language.cached_visual_prefix_residual_v1 import CachedVisualPrefixResidual
    from agrimoe.models.language.qwen_bridge import QwenVisionLanguageBridge
    from agrimoe.models.moe.qwen_revision2 import QwenRevision2MoEController

    q = TinyQwen()
    controller = QwenRevision2MoEController.install(q, make_config())
    model = SimpleNamespace(
        moe_controller=controller,
        _suppress_visual_prefix=False,
        cached_visual_prefix_residual=CachedVisualPrefixResidual(4, 6),
    )
    model.without_visual_prefix = lambda: QwenVisionLanguageBridge.without_visual_prefix(model)
    return model, q


@pytest.mark.parametrize(
    "condition",
    [
        "no_prefix",
        "dense_only",
        "mask0",
        "mask1",
        "mask2",
        "mask3",
        "random_router",
        "fixed_pair",
        "swap01",
    ],
)
def test_real_router_and_prefix_interventions_restore_even_on_error(condition):
    model, q = tiny_model()
    before = copy.deepcopy(q.state_dict())
    original = model.moe_controller.layers[0].specialists[0]
    with pytest.raises(RuntimeError, match="synthetic"):
        with p.intervention(model, condition):
            r = model.moe_controller.layers[0].router
            if condition == "no_prefix":
                assert model._suppress_visual_prefix
            elif condition == "dense_only":
                assert r.zeroed_specialists == set(range(4))
            elif condition.startswith("mask"):
                assert r.zeroed_specialists == {int(condition[-1])}
            elif condition == "random_router":
                assert r.force_random
            elif condition == "fixed_pair":
                assert r.forced_specialists == (0, 1)
            else:
                assert model.moe_controller.layers[0].specialists[1] is original
            raise RuntimeError("synthetic")
    assert not model._suppress_visual_prefix
    for layer in model.moe_controller.layers:
        assert layer.router.zeroed_specialists == set() and not layer.router.force_random
        assert layer.router.forced_specialists is None
    assert all(torch.equal(before[k], v) for k, v in q.state_dict().items())


def test_actual_residual_output_bypass_does_not_mutate_weights_or_leak_hook():
    model, _ = tiny_model()
    module = model.cached_visual_prefix_residual
    with torch.no_grad():
        module.projection.weight.normal_()
    x = torch.ones(1, 2, 6)
    mask = torch.ones(1, 2, dtype=torch.bool)
    mean = torch.arange(4.0).reshape(1, 4)
    normal = module(x, mask, mean)
    with p.intervention(model, "no_residual"):
        assert torch.equal(module(x, mask, mean), x)
    assert torch.equal(module(x, mask, mean), normal) and not module._forward_hooks


@pytest.fixture
def audit_fixture(config, tmp_path, monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with deterministic.strict_determinism():
        snapshot = evidence.execution_snapshot()
    out = tmp_path / "test_00"
    out.mkdir()
    meta = {"sample_id": "fixture", "visual_sha256": "a" * 64, "prompt_sha256": "b" * 64}
    p.d.write(tmp_path / "metadata.json", {"test": [meta]})
    setup = {
        "full_model_sha256": "x",
        "controls": {},
        "trainable_parameters": 0,
        "gpu_uuid": p.GPU_UUIDS[3],
    }
    runtime = {
        "before_full": "x",
        "after_full": "x",
        "controls_before": {},
        "controls_after": {},
        "gpu_uuid": p.GPU_UUIDS[3],
        "optimizer_updates": 0,
        "backward_calls": 0,
        "gradient_tensors_present": False,
        "peak_reserved_bytes": 1024,
        "execution": snapshot,
    }
    row = {
        "position": 0,
        "record_index": 0,
        "sample_id": "fixture",
        "prediction": "synthetic",
        "original_visual_sha256": "a" * 64,
        "visual_sha256": "a" * 64,
        "prompt_sha256": "b" * 64,
        "elapsed_seconds": 0.1,
        "trace": {
            "kind": "gen",
            "arm": "test_00",
            "position": 0,
            "stage2": 1,
            "lm": 2,
            "condition": "correct",
        },
    }
    job = {"id": "test_00", "partition": "test", "condition": "correct", "indices": [0]}
    monkeypatch.setattr(p, "prepared", lambda c: (tmp_path, [job]))
    return config, tmp_path, out, setup, runtime, row, job


@pytest.mark.parametrize(
    "drift", [None, "prompt", "visual", "lm", "grad", "gpu", "model", "update"]
)
def test_real_seal_audit_rejects_runtime_prompt_input_or_trace_drift(audit_fixture, drift):
    config, root, out, setup, runtime, row, job = audit_fixture
    if drift == "prompt":
        row["prompt_sha256"] = "e" * 64
    elif drift == "visual":
        row["visual_sha256"] = "e" * 64
    elif drift == "lm":
        row["trace"]["lm"] = 97
    elif drift == "grad":
        runtime["gradient_tensors_present"] = True
    elif drift == "gpu":
        runtime["gpu_uuid"] = p.GPU_UUIDS[4]
    elif drift == "model":
        runtime["after_full"] = "changed"
    elif drift == "update":
        runtime["optimizer_updates"] = 1
    for n, v in [("setup.json", setup), ("runtime.json", runtime)]:
        p.d.write(out / n, v)
    (out / "private_predictions.jsonl").write_text(json.dumps(row) + "\n")
    old.seal_directory(
        out, "measurement_seal.json", ["setup.json", "runtime.json", "private_predictions.jsonl"]
    )
    receipt = {
        "exit_code": 0,
        "measurement_seal_sha256": p.d.digest(out / "measurement_seal.json"),
        "gpu_uuid": p.GPU_UUIDS[3],
    }
    if drift:
        with pytest.raises(ValueError):
            p.audit_job(config, root, job, receipt)
    else:
        assert p.audit_job(config, root, job, receipt)["requests"] == 1


def test_cluster_intervals_use_image_clusters_and_have_expected_direction():
    groups = [("task", "same_image")] * 20 + [("task", "other_image")] * 20
    result = aggregate.cluster_interval([1] * 40, [0] * 40, groups, repeats=100)
    assert result["difference"] == result["ci95_lower"] == result["ci95_upper"] == 1
    same = aggregate.cluster_interval([0.5] * 40, [0.5] * 40, groups, repeats=100)
    assert same["difference"] == same["ci95_lower"] == same["ci95_upper"] == 0
    with pytest.raises(ValueError):
        aggregate.cluster_interval([1], [], groups, repeats=100)


@pytest.mark.parametrize("outcome", ["success", "first_failure"])
def test_real_queue_subprocesses_wait_for_baseline_and_keep_exit_receipts(
    config, tmp_path, monkeypatch, outcome
):
    from scripts import aggregate_agrimoe_paper_campaign_v1 as aggregation
    from scripts import tune_agrimoe_regularizer_lifecycle_v1 as resource

    root = tmp_path / "run"
    path = tmp_path / "config.json"
    p.d.write(path, config)
    jobs = [
        {"id": "dev_correct", "partition": "dev", "condition": "correct", "indices": [0]},
        {"id": "test_00", "partition": "test", "condition": "correct", "indices": [0]},
    ]
    monkeypatch.setattr(p, "validate", lambda c, ready=False: root)
    monkeypatch.setattr(p, "preflight", lambda c, path: {"fixture": True})
    monkeypatch.setattr(p, "prepared", lambda c: (tmp_path, jobs))
    monkeypatch.setattr(p, "audit_job", lambda c, r, j, receipt: {"job": j["id"], "status": "PASS"})

    def clean(c):
        if c["gpu_uuid"] != p.GPU_UUIDS[3]:
            raise ValueError("occupied")

    monkeypatch.setattr(resource, "check_gpu_resource", clean)
    actual_sleep = p.time.sleep
    monkeypatch.setattr(p.time, "sleep", lambda _: actual_sleep(0.01))
    completed = []
    monkeypatch.setattr(aggregation, "aggregate", lambda c, path: completed.append(True))
    launched = []
    code = """
import hashlib,json,sys
from pathlib import Path
out=Path(sys.argv[1]);outcome=sys.argv[2]
if out.name=='dev_correct' and outcome=='first_failure':raise SystemExit(7)
if out.name=='test_00':assert (out.parent/'baseline_barrier.json').exists()
(out/'marker.json').write_text('{}')
(out/'measurement_seal.json').write_text(json.dumps({'marker.json':hashlib.sha256((out/'marker.json').read_bytes()).hexdigest()}))
"""

    def command(path, job, uuid):
        launched.append(job["id"])
        return [sys.executable, "-c", code, str(root / job["id"]), outcome]

    monkeypatch.setattr(p, "worker_command", command)
    if outcome == "success":
        p.run(config, path)
        assert completed == [True] and launched == ["dev_correct", "test_00"]
        assert (root / "measurement_seal.json").exists()
        assert p.d.read(root / "test_00/receipt.json")["exit_code"] == 0
    else:
        with pytest.raises(ValueError, match="Campaign incomplete"):
            p.run(config, path)
        assert launched == ["dev_correct"] and completed == []
        assert p.d.read(root / "dev_correct/receipt.json")["exit_code"] == 7
        assert (root / "failure.json").exists() and not (root / "test_00").exists()


def test_lm_timing_hooks_count_calls_and_restore_on_exception(monkeypatch):
    clock = [0]

    class Event:
        def __init__(self, enable_timing):
            self.at = None

        def record(self):
            clock[0] += 1
            self.at = clock[0]

        def elapsed_time(self, other):
            return float(other.at - self.at)

    monkeypatch.setattr(torch.cuda, "Event", Event)
    model = SimpleNamespace(language_model=torch.nn.Linear(2, 2))
    with pytest.raises(RuntimeError, match="fixture"):
        with p.lm_timing(model, True) as events:
            model.language_model(torch.ones(1, 2))
            model.language_model(torch.ones(1, 2))
            assert len(events) == 2 and events[0][0].elapsed_time(events[0][1]) > 0
            raise RuntimeError("fixture")
    assert not model.language_model._forward_pre_hooks and not model.language_model._forward_hooks


@pytest.mark.parametrize(
    "drift",
    [
        "requests",
        "retry",
        "gpu_pool",
        "memory",
        "generation",
        "scope",
        "output",
        "condition",
        "model",
        "disabled",
    ],
)
def test_registration_rejects_workload_model_resource_and_scope_drift(config, drift):
    p.validate(config, True)
    if drift == "requests":
        config["budget"]["generation_requests"] -= 1
    elif drift == "retry":
        config["budget"]["automatic_retries"] = 1
    elif drift == "gpu_pool":
        config["resource"]["gpu_pool"].pop()
    elif drift == "memory":
        config["resource"]["allocator_cap_bytes"] *= 2
    elif drift == "generation":
        config["generation"]["min_new_tokens"] = 2
    elif drift == "scope":
        config["scope"]["parameter_updates"] = 1
    elif drift == "output":
        config["output_dir"] = "outputs/../other"
    elif drift == "condition":
        config["conditions"].pop()
    elif drift == "model":
        config["model_freeze"]["sha256"] = "f" * 64
    else:
        config["execution_enabled"] = False
    with pytest.raises(ValueError):
        p.validate(config, True)

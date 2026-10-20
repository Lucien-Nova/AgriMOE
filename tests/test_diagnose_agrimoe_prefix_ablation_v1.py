import json
import os
import subprocess
import sys
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts import agrimoe_prefix_probe_protocol_v1 as p
from scripts import agrimoe_visual_condition_probe_v1 as probe
from scripts import audit_agrimoe_prefix_ablation_v1 as auditor
from scripts import diagnose_agrimoe_prefix_ablation_v1 as runner

CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs/development/agrimoe_prefix_probe_20261020_v1.json"
)


@pytest.fixture
def draft():
    return p.read(CONFIG)


@pytest.fixture
def temporary_root(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setattr(p, "ROOT", root)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    return root


def approved(draft):
    config = deepcopy(draft)
    config.update(
        execution_enabled=True,
        approved_by_user=True,
        authorization_reference="synthetic unit test only",
        source_tree_sha256="a" * 64,
    )
    return config


def test_draft_validation_never_opens_assets_or_grants_execution(draft, monkeypatch):
    monkeypatch.setattr(runner.legacy, "checked", lambda *a, **k: pytest.fail("asset access"))
    assert p.validate(draft).name == draft["experiment_id"]
    with pytest.raises(ValueError, match="Execution disabled"):
        runner.run(draft, CONFIG, p.RESOURCE["gpu_uuid"])
    with pytest.raises(ValueError, match="Execution disabled"):
        runner.worker(draft, CONFIG)


def test_validate_cli_does_not_import_torch():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from scripts.diagnose_agrimoe_prefix_ablation_v1 import main; "
            f"main(['--config', {str(CONFIG)!r}]); assert 'torch' not in sys.modules",
        ],
        cwd=CONFIG.parents[2],
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    assert result.returncode == 0, result.stderr
    assert "assets not opened" in result.stdout


@pytest.mark.parametrize(
    "field,value",
    [
        ("timeout_seconds", True),
        ("seed", 1),
        ("max_retries", 1),
        ("replay_atol", 0.1),
        ("source_tree_sha256", "bad"),
        ("controller_plan", "../../escape.json"),
        ("output_dir", "outputs/old"),
        ("experiment_id", "../../escape"),
        ("execution_enabled", 1),
    ],
)
def test_registration_drift_rejected(draft, field, value):
    draft[field] = value
    with pytest.raises(ValueError):
        p.validate(draft)


@pytest.mark.parametrize("field", ["budget", "scope", "resource", "bindings"])
def test_pinned_contracts_cannot_change(draft, field):
    draft[field] = {}
    with pytest.raises(ValueError):
        p.validate(draft)


def test_bool_budget_and_test_scope_rejected(draft):
    draft["budget"]["optimizer_updates"] = False
    with pytest.raises(ValueError, match="Budget"):
        p.validate(draft)
    draft["budget"] = dict(p.BUDGET)
    draft["scope"]["formal_test_used"] = True
    with pytest.raises(ValueError, match="Scope"):
        p.validate(draft)


def test_disabled_trial_cannot_inherit_reference_approval(draft):
    assert p.read(p.REFERENCE)["approved_by_user"] is True
    assert draft["approved_by_user"] is False
    with pytest.raises(ValueError, match="Execution disabled"):
        p.authorize(draft, CONFIG)


def controller_tree(root, config):
    controller = root.parent / "autoresearch"
    plans = controller / "plans"
    plans.mkdir(parents=True)
    path = root / "config.json"
    p.write(path, config)
    plan_path = (root / config["controller_plan"]).resolve()
    plan = {
        "execution_enabled": True,
        "approved_by_user": True,
        "experiment_id": config["experiment_id"],
        "runtime_registration_sha256": p.digest(path),
        "budget": p.BUDGET,
        "scope": p.SCOPE,
    }
    p.write(plan_path, plan)
    p.write(
        controller / "workflow.json",
        {"approved_run_plans": [str(plan_path.relative_to(controller))]},
    )
    campaign = {
        "execution_enabled": True,
        "proposed_resource_envelope": p.ENVELOPE,
        "approved_gpu_uuids": [config["resource"]["gpu_uuid"]],
        "data_scope": {"sealed_test_native_access": False},
        "approved_trial_ids": [config["experiment_id"]],
    }
    campaign_path = plans / "research_campaign_20261020_v1.json"
    p.write(campaign_path, campaign)
    return path, controller, plan_path, campaign_path


def test_separate_trial_campaign_and_workflow_authorization(draft, temporary_root):
    config = approved(draft)
    path, controller, plan_path, campaign_path = controller_tree(temporary_root, config)
    assert p.authorize(config, path)[0] == controller
    campaign = p.read(campaign_path)
    campaign["execution_enabled"] = False
    campaign_path.write_text(json.dumps(campaign))
    with pytest.raises(ValueError, match="Campaign execution"):
        p.authorize(config, path)
    campaign["execution_enabled"] = True
    campaign["approved_trial_ids"] = []
    campaign_path.write_text(json.dumps(campaign))
    with pytest.raises(ValueError, match="Exact trial data scope"):
        p.authorize(config, path)
    campaign["approved_trial_ids"] = [config["experiment_id"]]
    campaign_path.write_text(json.dumps(campaign))
    (controller / "workflow.json").write_text('{"approved_run_plans": []}')
    with pytest.raises(ValueError, match="approved_run_plans"):
        p.authorize(config, path)


def test_direct_worker_needs_bounded_launcher_before_assets(draft, temporary_root, monkeypatch):
    config = approved(draft)
    path, *_ = controller_tree(temporary_root, config)
    monkeypatch.delenv("AGRIMOE_PREFIX_WORKER", raising=False)
    monkeypatch.setattr(runner.legacy, "checked", lambda *a, **k: pytest.fail("asset access"))
    with pytest.raises(ValueError, match="Bounded launcher"):
        runner.worker(config, path)


def test_campaign_lock_no_refunds_and_no_retry(draft, temporary_root):
    folder = temporary_root / "outputs/agrimoe_campaign_budget_research_campaign_20261020_v1"
    with p.campaign_slot(draft, "0" * 64) as lease:
        assert lease["fd"] >= 0
        with pytest.raises(RuntimeError, match="holds the lease"):
            with p.campaign_slot(draft, "0" * 64):
                pytest.fail("concurrent slot")
    receipt = p.read(folder / (draft["experiment_id"] + ".completion.json"))
    assert receipt["launcher_succeeded"] is True and receipt["reserved_seconds"] == 1800
    with pytest.raises(FileExistsError):
        with p.campaign_slot(draft, "0" * 64):
            pytest.fail("retry reached")
    for i in range(1, 8):
        other = {**draft, "experiment_id": f"agrimoe_prefix_probe_synthetic_{i}"}
        with pytest.raises(RuntimeError, match="synthetic failure"):
            with p.campaign_slot(other, "0" * 64):
                raise RuntimeError("synthetic failure")
    with pytest.raises(ValueError, match="budget exhausted"):
        with p.campaign_slot({**draft, "experiment_id": "agrimoe_prefix_probe_ninth"}, "0" * 64):
            pytest.fail("campaign expanded")
    assert len(list(folder.glob("*.reservation.json"))) == 8


def test_campaign_overrun_stops_future_slots(draft, temporary_root, monkeypatch):
    times = iter([0.0, 1801.0])
    monkeypatch.setattr(p.time, "monotonic", lambda: next(times))
    with pytest.raises(RuntimeError, match="reservation exceeded"):
        with p.campaign_slot(draft, "0" * 64):
            pass
    with pytest.raises(ValueError, match="stopped after budget overrun"):
        with p.campaign_slot({**draft, "experiment_id": "agrimoe_prefix_probe_next"}, "0" * 64):
            pytest.fail("overrun ignored")


class Stage2(nn.Module):
    def forward(self, batch):
        return None


class LM(nn.Module):
    def forward(self, **kwargs):
        return None


class TinyBridge:
    def __init__(self):
        self.stage2_model = Stage2().eval()
        self.language_model = LM().eval()
        self._suppress_visual_prefix = False

    @contextmanager
    def without_visual_prefix(self):
        self._suppress_visual_prefix = True
        try:
            yield
        finally:
            self._suppress_visual_prefix = False


def toy_forward(model, view):
    for _ in range(4):
        model.stage2_model(SimpleNamespace(task_ids=torch.zeros(1, dtype=torch.long)))
        for _ in range(2):
            model.language_model(
                inputs_embeds=torch.ones(1, 2, 3), attention_mask=torch.ones(1, 2), use_cache=False
            )
    ce = 2.0 if model._suppress_visual_prefix else p.PARENT_REPLAY_CE[view]
    return [{"matrix": [[ce, 3.0], [3.0, ce]]} for _ in range(2)]


def test_real_module_hooks_match_callback_counts_without_gpu():
    model = TinyBridge()
    with runner.ForwardCounter(model) as counter, torch.no_grad():
        result = probe.collect_conditions(
            model, counter.measured(lambda view: toy_forward(model, view))
        )
    assert counter.budget() == p.BUDGET and len(counter.events) == 60
    assert counter.condition_index == 5
    assert "summary" not in result
    assert not model.stage2_model._forward_pre_hooks
    assert not model.language_model._forward_pre_hooks


@pytest.mark.parametrize("fault", ["grad", "wrong_order", "batch", "extra", "incomplete", "cache"])
def test_hooks_reject_unregistered_work_before_forward(fault):
    model = TinyBridge()
    with runner.ForwardCounter(model) as counter:
        with pytest.raises(ValueError):
            with torch.set_grad_enabled(fault == "grad"):

                def evaluate(view):
                    if fault == "incomplete":
                        return [{"matrix": [[2.0, 3.0], [3.0, 2.0]]}] * 2
                    if fault == "wrong_order":
                        model.language_model(
                            inputs_embeds=torch.ones(1, 2, 3),
                            attention_mask=torch.ones(1, 2),
                            use_cache=False,
                        )
                    if fault == "batch":
                        model.stage2_model(
                            SimpleNamespace(task_ids=torch.zeros(2, dtype=torch.long))
                        )
                    if fault == "cache":
                        model.stage2_model(
                            SimpleNamespace(task_ids=torch.zeros(1, dtype=torch.long))
                        )
                        model.language_model(
                            inputs_embeds=torch.ones(1, 2, 3),
                            attention_mask=torch.ones(1, 2),
                            use_cache=True,
                        )
                    result = toy_forward(model, view)
                    if fault == "extra":
                        model.stage2_model(
                            SimpleNamespace(task_ids=torch.zeros(1, dtype=torch.long))
                        )
                    return result

                counter.measured(evaluate)("correct")
    assert not model.stage2_model._forward_pre_hooks


def test_supervisor_kills_only_owned_group_and_keeps_failure(draft, temporary_root, monkeypatch):
    config = approved(draft)
    path, controller, plan_path, campaign_path = controller_tree(temporary_root, config)
    monkeypatch.setattr(runner, "_clean_git", lambda *a: None)
    monkeypatch.setattr(runner.legacy, "tree_digest", lambda: config["source_tree_sha256"])
    monkeypatch.setattr(
        "scripts.tune_agrimoe_regularizer_lifecycle_v1.check_gpu_resource", lambda *a: None
    )
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **k: "1" * 40)
    monkeypatch.setenv("GITHUB_TOKEN", "synthetic_not_a_credential")
    killed, launched = [], []

    class Process:
        pid = 424242
        calls = 0

        def wait(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired("synthetic worker", 1800)
            return -9

        def poll(self):
            return None

    def start(command, **kwargs):
        launched.append((command, kwargs))
        assert kwargs["pass_fds"] and kwargs["start_new_session"] is True
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == p.RESOURCE["gpu_uuid"]
        assert "GITHUB_TOKEN" not in kwargs["env"]
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        assert kwargs["env"]["TRANSFORMERS_OFFLINE"] == "1"
        assert kwargs["env"]["HF_HUB_DISABLE_TELEMETRY"] == "1"
        return Process()

    monkeypatch.setattr(runner.subprocess, "Popen", start)
    monkeypatch.setattr(runner.os, "killpg", lambda pid, sig: killed.append(pid))
    with pytest.raises(subprocess.TimeoutExpired):
        runner.run(config, path, p.RESOURCE["gpu_uuid"])
    assert killed == [424242] and len(launched) == 1
    out = temporary_root / config["output_dir"]
    assert p.read(out / "failure.json")["automatic_retry"] is False
    folder = temporary_root / "outputs/agrimoe_campaign_budget_research_campaign_20261020_v1"
    assert (
        p.read(folder / (config["experiment_id"] + ".completion.json"))["launcher_succeeded"]
        is False
    )
    with pytest.raises(ValueError, match="Output already exists"):
        runner.run(config, path, p.RESOURCE["gpu_uuid"])


@pytest.fixture
def sealed_synthetic_run(draft, temporary_root):
    config = approved(draft)
    config_path = temporary_root / "config.json"
    p.write(config_path, config)
    sha = p.digest(config_path)
    out = p.validate(config, ready=True)
    out.mkdir(parents=True)
    folder = temporary_root / "outputs/agrimoe_campaign_budget_research_campaign_20261020_v1"
    folder.mkdir()
    reservation = folder / (config["experiment_id"] + ".reservation.json")
    base = {"trial_id": config["experiment_id"], "config_sha256": sha, "reserved_seconds": 1800}
    p.write(reservation, base)
    p.write(
        folder / (config["experiment_id"] + ".completion.json"),
        {**base, "elapsed_seconds": 1.0, "launcher_succeeded": True},
    )
    model = TinyBridge()
    with runner.ForwardCounter(model) as counter, torch.no_grad():
        measurements = probe.collect_conditions(
            model, counter.measured(lambda view: toy_forward(model, view))
        )
    controls = {
        "any_training": False,
        "any_requires_grad": False,
        "auxiliary_weight": 0.0,
        "layers": [{"active_noise": 0.0, "config": {"capacity_factor": 2.0}}],
    }
    p.write(out / "registration.json", config)
    p.write(
        out / "provenance.json",
        {
            "config_sha256": sha,
            "source_tree_sha256": "a" * 64,
            "project_commit": "1" * 40,
            "controller_commit": "2" * 40,
            "reservation_sha256": p.digest(reservation),
        },
    )
    p.write(out / "measurements.json", measurements)
    p.write(out / "actual_budget.json", counter.budget())
    p.write(out / "forward_trace.json", counter.events)
    p.write(
        out / "runtime_audit.json",
        {
            "device_uuid": config["resource"]["gpu_uuid"],
            "before_state_dict_sha256": "b" * 64,
            "after_state_dict_sha256": "b" * 64,
            "controls_before": controls,
            "controls_after": controls,
            "setup_forwards_forbidden": True,
            "all_gradients_none": True,
            "prefix_restored": True,
            "cuda_max_memory_allocated": 0,
            "cuda_max_memory_reserved": 0,
        },
    )
    p.write(
        out / "measurement_seal.json",
        {
            "sealed_before_summary": True,
            "artifacts": {name: p.digest(out / name) for name in p.SEALED},
        },
    )
    p.write(out / "result.json", probe.summarize_conditions(measurements["measurements"]))
    return config, sha, out, folder


def test_independent_cpu_audit_of_synthetic_trace(sealed_synthetic_run, monkeypatch):
    config, sha, out, _ = sealed_synthetic_run
    monkeypatch.setattr(
        probe, "summarize_conditions", lambda *a, **k: pytest.fail("shared summarizer")
    )
    auditor.audit(config, sha)
    report = p.read(out / "completion_audit.json")
    assert report["status"] == "CPU_AUDIT_PASS"
    assert (
        report["gpu_replayed"] is False and report["full_weights_independently_verified"] is False
    )
    assert report["promote"] is False
    with pytest.raises(FileExistsError):
        auditor.audit(config, sha)


@pytest.mark.parametrize(
    "fault",
    [
        "hash",
        "counts",
        "trace_grad",
        "trace_prefix",
        "frozen",
        "controls",
        "allocator",
        "promote",
        "summary",
        "offdiagonal_replay",
        "receipt",
        "elapsed",
    ],
)
def test_independent_audit_rejects_corrupt_even_resealed_records(sealed_synthetic_run, fault):
    config, sha, out, folder = sealed_synthetic_run
    file = "measurements.json"
    if fault == "counts":
        file = "actual_budget.json"
    elif fault.startswith("trace_"):
        file = "forward_trace.json"
    elif fault in ("frozen", "controls", "allocator"):
        file = "runtime_audit.json"
    elif fault in ("promote", "summary"):
        file = "result.json"
    elif fault in ("receipt", "elapsed"):
        file = folder / (config["experiment_id"] + ".completion.json")
    target = file if isinstance(file, Path) else out / file
    value = p.read(target)
    if fault == "counts":
        value["optimizer_updates"] = False
    elif fault == "trace_grad":
        value[0]["grad_enabled"] = True
    elif fault == "trace_prefix":
        value[0]["prefix_suppressed"] = True
    elif fault == "frozen":
        value["after_state_dict_sha256"] = "c" * 64
    elif fault == "controls":
        value["controls_after"]["any_training"] = True
    elif fault == "allocator":
        value["cuda_max_memory_reserved"] = 21 * 1024**3
    elif fault == "promote":
        value["promote"] = True
    elif fault == "summary":
        value["mean_crop_ce"]["correct"] += 0.1
    elif fault == "receipt":
        value["launcher_succeeded"] = False
    elif fault == "elapsed":
        value["elapsed_seconds"] = 1801.0
    elif fault in ("hash", "offdiagonal_replay"):
        value["measurements"]["correct_replay"][0]["matrix"][0][1] += 0.1
    target.write_text(json.dumps(value))
    if fault != "hash":
        seal = p.read(out / "measurement_seal.json")
        seal["artifacts"] = {name: p.digest(out / name) for name in p.SEALED}
        (out / "measurement_seal.json").write_text(json.dumps(seal))
    with pytest.raises(ValueError):
        auditor.audit(config, sha)
    assert not (out / "completion_audit.json").exists()


def test_worker_seals_before_summary_and_rejects_overwrite(tmp_path, monkeypatch):
    p.write(tmp_path / "registration.json", {"synthetic": True})
    p.write(tmp_path / "provenance.json", {"synthetic": True})
    measurements = {
        "measurements": {name: [{"matrix": [[2.0, 3.0], [3.0, 2.0]]}] * 2 for name in p.CONDITIONS}
    }
    original = probe.summarize_conditions
    observed = []

    def after_seal(raw):
        seal = p.read(tmp_path / "measurement_seal.json")
        assert seal["sealed_before_summary"] is True
        assert set(seal["artifacts"]) == p.SEALED
        for name, sha in seal["artifacts"].items():
            assert p.digest(tmp_path / name) == sha
        assert not (tmp_path / "result.json").exists()
        observed.append("sealed")
        return original(raw)

    monkeypatch.setattr(probe, "summarize_conditions", after_seal)
    runner.seal_measurements(tmp_path, measurements, p.BUDGET, [], {"synthetic": True})
    assert observed == ["sealed"]
    with pytest.raises(FileExistsError):
        runner.seal_measurements(tmp_path, measurements, p.BUDGET, [], {"synthetic": True})


def test_partially_installed_hooks_removed_after_install_failure(monkeypatch):
    model = TinyBridge()

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic hook installation failure")

    monkeypatch.setattr(model.language_model, "register_forward_pre_hook", fail)
    with pytest.raises(RuntimeError, match="hook installation failure"):
        with runner.ForwardCounter(model):
            pytest.fail("hook setup should fail before body")
    assert not model.stage2_model._forward_pre_hooks


def test_output_symlink_and_nonfinite_json_rejected(draft, temporary_root):
    outputs = temporary_root / "outputs"
    outputs.mkdir()
    other = outputs / "other"
    other.mkdir()
    (temporary_root / draft["output_dir"]).symlink_to(other, target_is_directory=True)
    with pytest.raises(ValueError, match="symlinked or escaped"):
        p.validate(draft)
    bad = temporary_root / "invalid.json"
    bad.write_text('{"value": NaN}')
    with pytest.raises(ValueError, match="Nonfinite JSON"):
        p.read(bad)


@pytest.mark.parametrize("trial", [None, "../escape", "x" * 200])
def test_lease_rejects_unsafe_ids_before_writing(draft, temporary_root, trial):
    draft["experiment_id"] = trial
    with pytest.raises(ValueError, match="reservation identity"):
        with p.campaign_slot(draft, "0" * 64):
            pytest.fail("invalid identity accepted")
    assert not (temporary_root / "outputs").exists()


def test_historical_parent_replay_failure_is_preserved_after_seal(tmp_path):
    p.write(tmp_path / "registration.json", {"synthetic": True})
    p.write(tmp_path / "provenance.json", {"synthetic": True})
    measurements = {
        "measurements": {name: [{"matrix": [[2.0, 3.0], [3.0, 2.0]]}] * 2 for name in p.CONDITIONS}
    }
    with pytest.raises(ValueError, match="Historical parent baseline did not replay"):
        runner.seal_measurements(
            tmp_path,
            measurements,
            p.BUDGET,
            [],
            {"synthetic": True},
            parent_replay_ce=p.PARENT_REPLAY_CE,
        )
    assert (tmp_path / "measurement_seal.json").is_file()
    assert not (tmp_path / "result.json").exists()


def test_cpu_synthetic_worker_seal_and_independent_audit_end_to_end(
    draft, temporary_root, monkeypatch
):
    """Exercise orchestration only: every data/GPU/loader dependency is synthetic."""
    from contextlib import nullcontext
    from dataclasses import dataclass

    config = approved(draft)
    config_path, _, plan_path, campaign_path = controller_tree(temporary_root, config)
    sha = p.digest(config_path)
    paths = {key: temporary_root / (key + ".synthetic") for key in config["bindings"]}
    samples = [SimpleNamespace(answer=f"answer_{i}", sample_id=f"synthetic_{i}") for i in range(4)]
    records = [
        {"sample_id": s.sample_id, "answer": s.answer, "source": str(i // 2), "entity": str(i)}
        for i, s in enumerate(samples)
    ]
    p.write(paths["selection"], {"selection": {"indices": [0, 1, 2, 3], "records": records}})
    p.write(
        paths["source_config"],
        {
            "inputs": {
                key: {"path": "synthetic/" + key, "sha256": "d" * 64}
                for key in ("parent", "vocabulary", "query_config", "moe_config")
            },
            "qwen": {"files": {}, "path": "synthetic-unused"},
        },
    )
    aliases = {spec["path"]: paths[key] for key, spec in config["bindings"].items()}

    @dataclass
    class RouterConfig:
        capacity_factor: float = 2.0

    class FrozenTiny(nn.Module):
        without_visual_prefix = TinyBridge.without_visual_prefix

        def __init__(self):
            super().__init__()
            self.scalar = nn.Parameter(torch.ones(1))
            self.stage2_model, self.language_model = Stage2(), LM()
            self._suppress_visual_prefix = False
            self.use_vision_boundaries = False
            self.auxiliary_weight = 0.0
            self.max_answer_tokens, self.max_sequence_tokens = 128, 1024
            self.tokenizer = SimpleNamespace(eos_token_id=1)
            self.moe_controller = SimpleNamespace(
                router_locked=False,
                layers=[
                    SimpleNamespace(config=RouterConfig(), router=SimpleNamespace(active_noise=0.0))
                ],
            )

    model = FrozenTiny()
    parent = {name: value.clone() for name, value in model.state_dict().items()}
    loads = []

    def load(path, **kwargs):
        loads.append(path)
        assert kwargs == {"map_location": "cpu", "weights_only": False}
        if path == paths["train_pack"]:
            return {"train": samples}
        assert path == paths["parent"]
        return {"trainable_model": parent}

    def matrix(model, collator, views, answers, contracts, crop, blind, counts):
        for _ in range(2):
            model.stage2_model(SimpleNamespace(task_ids=torch.zeros(1, dtype=torch.long)))
            for _ in range(2):
                model.language_model(
                    inputs_embeds=torch.ones(1, 2, 3),
                    attention_mask=torch.ones(1, 2),
                    use_cache=False,
                )
        counts["pair_evaluation_stage2_sample_forwards"] += 2
        counts["pair_evaluation_teacher_forced_sample_forwards"] += 4
        ce = 2.0 if model._suppress_visual_prefix else p.PARENT_REPLAY_CE[views]
        return torch.tensor([[ce, 3.0], [3.0, ce]])

    pair = SimpleNamespace(
        PAIRS=((0, 1), (2, 3)),
        matrix_forward=matrix,
        pair_views=lambda crop, samples, subset, condition: condition,
    )
    crop = SimpleNamespace(
        base=SimpleNamespace(
            science=SimpleNamespace(sample_id=lambda s: s.sample_id),
            token_contract=lambda *args: {},
        ),
        shared=SimpleNamespace(build=lambda *args: (model, None, None)),
        disable_language_checkpointing=lambda model: None,
        mode_guard=lambda model: None,
    )
    modules = {"pair_code": pair, "crop_code": crop, "blind_code": SimpleNamespace()}
    by_path = {paths[key]: module for key, module in modules.items()}
    monkeypatch.setattr(
        runner.legacy, "checked", lambda spec: aliases.get(spec["path"], temporary_root)
    )
    monkeypatch.setattr(runner.legacy, "load_module", lambda name, path: by_path[path])
    monkeypatch.setattr(runner.legacy, "tree_digest", lambda: config["source_tree_sha256"])
    monkeypatch.setattr(torch, "load", load)
    monkeypatch.setattr(torch, "autocast", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a: SimpleNamespace(uuid=p.RESOURCE["gpu_uuid"], total_memory=48 * 1024**3),
    )
    caps = []
    monkeypatch.setattr(
        torch.cuda, "set_per_process_memory_fraction", lambda value: caps.append(value)
    )
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr("scripts.run_agrimoe_track_b.seed_everything", lambda *a: None)
    monkeypatch.setattr(
        "scripts.tune_agrimoe_regularizer_lifecycle_v1.check_gpu_resource", lambda *a: None
    )
    out = p.validate(config, ready=True)
    with p.campaign_slot(config, sha) as lease:
        out.mkdir()
        p.write(out / "registration.json", config)
        p.write(
            out / "provenance.json",
            {
                "config_sha256": sha,
                "source_tree_sha256": config["source_tree_sha256"],
                "controller_plan_sha256": p.digest(plan_path),
                "campaign_sha256": p.digest(campaign_path),
                "reservation_sha256": p.digest(lease["reservation"]),
                "project_commit": "1" * 40,
                "controller_commit": "2" * 40,
            },
        )
        monkeypatch.setenv("AGRIMOE_PREFIX_WORKER", str(out))
        monkeypatch.setenv("AGRIMOE_PREFIX_LEASE_FD", str(lease["fd"]))
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", p.RESOURCE["gpu_uuid"])
        runner.worker(config, config_path)
    assert loads == [paths["train_pack"], paths["parent"]]
    assert caps == [20 / 48]
    assert p.read(out / "actual_budget.json") == p.BUDGET
    assert model._suppress_visual_prefix is False and not model.scalar.requires_grad
    assert torch.equal(model.scalar, parent["scalar"])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    auditor.audit(config, sha)
    assert p.read(out / "completion_audit.json")["gpu_replayed"] is False


def test_setup_forward_guard_prevents_uncounted_inference_and_cleans_up():
    module = nn.Linear(1, 1)
    with pytest.raises(RuntimeError, match="Unregistered forward during model setup"):
        with runner.no_setup_forwards():
            module(torch.ones(1, 1))
    assert module(torch.ones(1, 1)).shape == (1, 1)


def test_device_can_vary_but_must_be_approved_per_trial(draft, temporary_root):
    config = approved(draft)
    alternate = "GPU-7908f748-7881-e0b3-8f8a-2072cefa1d75"
    config["resource"]["gpu_uuid"] = alternate
    p.validate(config, ready=True)
    path, controller, _, campaign_path = controller_tree(temporary_root, config)
    campaign = p.read(campaign_path)
    campaign["approved_gpu_uuids"] = [p.RESOURCE["gpu_uuid"]]
    campaign_path.write_text(json.dumps(campaign))
    with pytest.raises(ValueError, match="Selected GPU not approved"):
        p.authorize(config, path)
    campaign["approved_gpu_uuids"].append(alternate)
    campaign_path.write_text(json.dumps(campaign))
    assert p.authorize(config, path)[0] == controller
    campaign["approved_gpu_uuids"].append(alternate)
    campaign_path.write_text(json.dumps(campaign))
    with pytest.raises(ValueError, match="device allowlist"):
        p.authorize(config, path)


def test_runtime_gpu_must_match_registration(sealed_synthetic_run):
    config, sha, out, _ = sealed_synthetic_run
    runtime = p.read(out / "runtime_audit.json")
    runtime["device_uuid"] = "GPU-7908f748-7881-e0b3-8f8a-2072cefa1d75"
    (out / "runtime_audit.json").write_text(json.dumps(runtime))
    seal = p.read(out / "measurement_seal.json")
    seal["artifacts"]["runtime_audit.json"] = p.digest(out / "runtime_audit.json")
    (out / "measurement_seal.json").write_text(json.dumps(seal))
    with pytest.raises(ValueError, match="Runtime GPU UUID differs"):
        auditor.audit(config, sha)

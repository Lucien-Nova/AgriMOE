import copy
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn

from scripts import diagnose_agrimoe_update_stability_v1 as runner


def model_and_optimizer(lr=0.01):
    model = nn.ModuleDict({"bridge": nn.Linear(1, 1, bias=False), "base": nn.Linear(1, 1)})
    model.requires_grad_(False)
    model["bridge"].weight.requires_grad_(True)
    with torch.no_grad():
        model["bridge"].weight.fill_(1.0)
    optimizer = torch.optim.AdamW(model["bridge"].parameters(), lr=lr, weight_decay=0.01)
    return model, optimizer, ["bridge.weight"]


def loss_factory(model):
    def losses():
        for _ in range(2):
            yield model["bridge"](torch.ones(1, 1)).square().mean()

    return losses


def test_one_step_measures_actual_update_and_clipping():
    model, optimizer, names = model_and_optimizer()
    before = model["bridge"].weight.detach().clone()
    frozen = runner.fingerprint(model["base"].state_dict())
    result = runner.audited_update(model, optimizer, names, loss_factory(model))
    assert result["optimizer_updates"] == 1 and result["backward_calls"] == 2
    assert result["grad_norm_before_clip"] == pytest.approx(2.0)
    assert result["grad_norm_after_clip"] <= 1.0
    assert result["parameter_update_l2"] == pytest.approx(
        float((model["bridge"].weight - before).norm())
    )
    assert result["changed_element_fraction"] == 1.0
    assert result["frozen_invariant"]
    assert runner.fingerprint(model["base"].state_dict()) == frozen
    assert "torch.float32" in result["optimizer_state_dtypes"]


def test_zero_lr_is_reported_not_called_improvement():
    model, optimizer, names = model_and_optimizer(lr=0.0)
    result = runner.audited_update(model, optimizer, names, loss_factory(model))
    assert result["parameter_update_l2"] == 0.0
    assert result["changed_element_fraction"] == 0.0


def test_optimizer_state_cannot_leak_between_arms():
    model, optimizer, names = model_and_optimizer()
    runner.audited_update(model, optimizer, names, loss_factory(model))
    with pytest.raises(ValueError, match="fresh optimizer"):
        runner.audited_update(model, optimizer, names, loss_factory(model))


@pytest.mark.parametrize("names", [[], ["bridge.weight", "bridge.weight"], ["missing"]])
def test_bad_parameter_whitelist(names):
    model, optimizer, _ = model_and_optimizer()
    with pytest.raises(ValueError, match="active parameter"):
        runner.audited_update(model, optimizer, names, loss_factory(model))


def test_trainable_or_optimizer_whitelist_mismatch():
    model, optimizer, names = model_and_optimizer()
    model["base"].weight.requires_grad_(True)
    with pytest.raises(ValueError, match="trainable parameter"):
        runner.audited_update(model, optimizer, names, loss_factory(model))
    model["base"].weight.requires_grad_(False)
    optimizer = torch.optim.AdamW(model["base"].parameters())
    with pytest.raises(ValueError, match="optimizer whitelist"):
        runner.audited_update(model, optimizer, names, loss_factory(model))


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_loss_rejected_before_step(value):
    model, optimizer, names = model_and_optimizer()
    before = runner.fingerprint(model.state_dict())

    def losses():
        yield model["bridge"].weight.sum() * value

    with pytest.raises(ValueError, match="nonfinite"):
        runner.audited_update(model, optimizer, names, losses)
    assert runner.fingerprint(model.state_dict()) == before
    assert not optimizer.state


def test_nonfinite_gradients_rejected():
    model, optimizer, names = model_and_optimizer()
    model["bridge"].weight.register_hook(lambda grad: grad * float("nan"))
    with pytest.raises(ValueError, match="active gradient"):
        runner.audited_update(model, optimizer, names, loss_factory(model))
    assert not optimizer.state


def test_frozen_parameter_mutation_rejected():
    model, optimizer, names = model_and_optimizer()

    def losses():
        with torch.no_grad():
            model["base"].weight.add_(1.0)
        yield from loss_factory(model)()

    with pytest.raises(ValueError, match="frozen state"):
        runner.audited_update(model, optimizer, names, losses)


def test_backward_budget_rejected():
    for count in (1, 3):
        model, optimizer, names = model_and_optimizer()

        def losses():
            for _ in range(count):
                yield model["bridge"].weight.square().mean()

        with pytest.raises(ValueError, match="budget|two micro"):
            runner.audited_update(model, optimizer, names, losses)
        assert not optimizer.state


def measurements():
    rows = [{"matrix": [[2.0, 3.0], [4.0, 2.0]]}, {"matrix": [[2.0, 4.0], [3.0, 2.0]]}]
    return {
        a: {
            "before": {c: copy.deepcopy(rows) for c in runner.MEASUREMENT_ORDER},
            "after": {c: copy.deepcopy(rows) for c in runner.CONDITIONS},
        }
        for a in runner.ARMS
    }


def test_summary_is_non_promoting_and_one_step_only():
    data = measurements()
    for row in data["candidate"]["after"]["correct"]:
        row["matrix"][0][0] -= 0.2
        row["matrix"][1][1] -= 0.2
    result = runner.summarize(data, {"replay_atol": 1e-5, "replay_rtol": 1e-5})
    assert result["candidate_delta_advantage"] == pytest.approx(0.2)
    assert result["supports_one_step_lr_sensitivity"]
    assert result["promote"] is False
    assert result["independent_confirmation"] is False


def test_replay_check_cannot_hide_cancelling_cell_errors():
    data = measurements()
    m = data["control"]["before"]["correct_replay"][0]["matrix"]
    m[0][0] += 0.1
    m[1][1] -= 0.1
    with pytest.raises(ValueError, match="baseline replay"):
        runner.summarize(data, {"replay_atol": 1e-5, "replay_rtol": 1e-5})


def test_independent_baseline_mismatch_rejected():
    data = measurements()
    for key in ("correct", "correct_replay"):
        data["candidate"]["before"][key][0]["matrix"][0][0] += 1.0
    with pytest.raises(ValueError, match="arm baselines"):
        runner.summarize(data, {"replay_atol": 1e-5, "replay_rtol": 1e-5})


@pytest.mark.parametrize(
    "rows", [[], [{"matrix": [[1.0]]}] * 2, [{"matrix": [[float("nan"), 0.0], [0.0, 1.0]]}] * 2]
)
def test_corrupt_measurements_rejected(rows):
    with pytest.raises(ValueError):
        runner.loss_from_rows(rows)


def test_exact_budget_and_real_config():
    config = runner.read(
        runner.ROOT / "configs/development/agrimoe_update_stability_20261019_v1.json"
    )
    assert config["budget"] == runner.BUDGET
    assert runner.BUDGET["training_stage2_sample_forwards"] == 2 * 4
    assert runner.BUDGET["pair_evaluation_stage2_sample_forwards"] == 2 * 7 * 4
    assert runner.BUDGET["pair_evaluation_teacher_forced_sample_forwards"] == 2 * 7 * 8
    assert runner.BUDGET["fresh_generations"] == 0
    assert not config["execution_enabled"]
    assert not config["approved_by_user"]
    changed = copy.deepcopy(config)
    changed["budget"]["optimizer_updates"] += 1
    with pytest.raises(ValueError, match="fixed budget"):
        runner.validate(changed)


def test_disabled_run_never_spawns_process():
    with patch.object(runner.subprocess, "Popen") as spawn:
        with pytest.raises(ValueError, match="disabled"):
            runner.run({"execution_enabled": False}, Path("unused"), None)
        spawn.assert_not_called()


def test_write_refuses_overwrite_and_nonfinite(tmp_path):
    path = tmp_path / "record.json"
    runner.write(path, {"value": 1.0})
    with pytest.raises(FileExistsError):
        runner.write(path, {})
    assert json.loads(path.read_text()) == {"value": 1.0}
    with pytest.raises(ValueError):
        runner.write(tmp_path / "nonfinite.json", {"value": float("nan")})


@pytest.mark.parametrize("outcome", ["timeout", "interrupted", "worker_failed"])
def test_launcher_bounds_and_records_failures(tmp_path, monkeypatch, outcome):
    import subprocess
    from unittest.mock import Mock

    config = {
        "controller_plan": str(tmp_path / "controller" / "plans" / "plan.json"),
        "execution_enabled": True,
        "approved_by_user": True,
        "timeout_seconds": 1800,
        "resource": {
            "gpu_uuid": "GPU-test",
            "min_free_bytes": 24000 * 1024**2,
            "cuda_allocator_cap_bytes": 20 * 1024**3,
            "require_no_compute_apps": True,
        },
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    plan_path = Path(config["controller_plan"])
    plan_path.parent.mkdir(parents=True)
    plan_path.write_text(json.dumps({"runtime_registration_sha256": runner.digest(path)}))
    out = tmp_path / "new_run"
    monkeypatch.setattr(runner, "validate", lambda config: ({}, {}, out))
    monkeypatch.setattr(runner, "tree_digest", lambda: "tree")
    monkeypatch.setattr(
        runner.subprocess,
        "check_output",
        lambda *args, **kwargs: "commit" if kwargs.get("text") else b"",
    )
    process = Mock(pid=123456)
    process.poll.return_value = None
    if outcome == "timeout":
        process.wait.side_effect = [subprocess.TimeoutExpired("fake", 1800), 0]
    elif outcome == "interrupted":
        process.wait.side_effect = [KeyboardInterrupt(), 0]
    else:
        process.wait.return_value = 1
    with (
        patch.object(runner.subprocess, "Popen", return_value=process) as spawn,
        patch.object(runner.os, "killpg") as kill,
    ):
        with pytest.raises((RuntimeError, KeyboardInterrupt)):
            runner.run(config, path, "GPU-test")
        assert spawn.call_count == 1
        assert spawn.call_args.kwargs["start_new_session"] is True
        assert process.wait.call_args_list[0].kwargs["timeout"] == 1800
        assert kill.call_count == (outcome != "worker_failed")
    failure = runner.read(out / "failure.json")
    assert not failure["automatic_retry"]
    assert not (out / "result.json").exists()


def test_frozen_buffer_replacement_rejected():
    model, optimizer, names = model_and_optimizer()
    model.register_buffer("counter", torch.zeros(1))

    def losses():
        model.counter = torch.ones(1)
        yield from loss_factory(model)()

    with pytest.raises(ValueError, match="frozen state"):
        runner.audited_update(model, optimizer, names, losses)


@pytest.mark.parametrize("tamper", [None, "frozen_tensor", "norm", "seal"])
def test_cpu_audit_replays_seal_summary_and_small_tensors(tmp_path, monkeypatch, tamper):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    out = tmp_path / "outputs" / "agrimoe_update_stability_fixture"
    out.mkdir(parents=True)
    data = measurements()
    parent = None
    for arm in runner.ARMS:
        model, optimizer, names = model_and_optimizer()
        if parent is None:
            parent = {n: t.clone() for n, t in model.state_dict().items()}
        else:
            model.load_state_dict(parent)
        report = runner.audited_update(model, optimizer, names, loss_factory(model))
        data[arm]["update"] = report
        data[arm]["initial_active_sha256"] = runner.fingerprint({n: parent[n] for n in names})
        data[arm]["initial_frozen_sha256"] = runner.fingerprint(
            {n: t for n, t in parent.items() if n not in names}
        )
        state = {n: t.clone() for n, t in model.state_dict().items()}
        if tamper == "frozen_tensor" and arm == "candidate":
            state["base.weight"].add_(1.0)
        torch.save({"trainable_model": state}, out / (arm + ".pt"))
    torch.save({"trainable_model": parent}, tmp_path / "parent.pt")
    (tmp_path / "names.json").write_text(json.dumps({"trainable_names": {"bridge": names}}))

    def binding(name):
        return {"path": name, "sha256": runner.digest(tmp_path / name)}

    config = {
        "output_dir": str(out.relative_to(tmp_path)),
        "replay_atol": 1e-5,
        "replay_rtol": 1e-5,
        "bindings": {"parent": binding("parent.pt"), "optimizer_audit": binding("names.json")},
    }
    if tamper == "norm":
        data["candidate"]["update"]["parameter_update_l2"] += 1.0
    runner.write(out / "registration.json", config)
    runner.write(out / "measurements.json", data)
    runner.write(out / "actual_budget.json", runner.BUDGET)
    runner.write(out / "result.json", runner.summarize(data, config))
    names = (
        "registration.json",
        "measurements.json",
        "actual_budget.json",
        "control.pt",
        "candidate.pt",
    )
    runner.write(
        out / "measurement_seal.json",
        {"sealed_before_summary": True, "artifacts": {n: runner.digest(out / n) for n in names}},
    )
    if tamper == "seal":
        (out / "measurements.json").write_text("{}")
    if tamper is None:
        runner.audit(config)
        report = runner.read(out / "completion_audit.json")
        assert report["status"] == "CPU_AUDIT_PASS"
        assert report["small_checkpoint_tensor_audit"] is True
        assert report["full_frozen_base_audit"] == "runtime_only"
        assert report["gpu_replayed"] is False
    else:
        with pytest.raises(ValueError):
            runner.audit(config)
        assert not (out / "completion_audit.json").exists()


def test_nonfinite_counterfactual_measurement_rejected():
    data = measurements()
    data["candidate"]["after"]["zero_visual"][0]["matrix"][0][0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite matrix"):
        runner.summarize(data, {"replay_atol": 1e-5, "replay_rtol": 1e-5})


def test_missing_measurement_condition_rejected():
    data = measurements()
    del data["candidate"]["before"]["correct_replay"]
    with pytest.raises(ValueError, match="conditions differ"):
        runner.summarize(data, {"replay_atol": 1e-5, "replay_rtol": 1e-5})


def test_binding_detects_file_change(tmp_path):
    path = tmp_path / "asset"
    path.write_bytes(b"before")
    spec = {"path": str(path), "sha256": runner.digest(path)}
    runner.checked(spec)
    path.write_bytes(b"after")
    with pytest.raises(ValueError, match="SHA mismatch"):
        runner.checked(spec)


def test_unused_auxiliary_head_reported_and_not_updated():
    model, _, names = model_and_optimizer()
    model["unused_head"] = nn.Linear(1, 1, bias=False)
    names.append("unused_head.weight")
    optimizer = torch.optim.AdamW([dict(model.named_parameters())[n] for n in names])
    before = model["unused_head"].weight.detach().clone()
    result = runner.audited_update(model, optimizer, names, loss_factory(model))
    assert result["parameters_without_gradient"] == ["unused_head.weight"]
    assert torch.equal(before, model["unused_head"].weight)


def test_all_missing_gradients_rejected():
    model, optimizer, names = model_and_optimizer()

    def losses():
        for _ in range(2):
            yield torch.tensor(1.0, requires_grad=True)

    with pytest.raises(ValueError, match="missing/nonfinite active gradient"):
        runner.audited_update(model, optimizer, names, losses)
    assert not optimizer.state


def test_real_pre_update_path_accepts_four_conditions_without_fake_after_state():
    calls = []
    rows = measurements()["control"]["before"]["correct"]

    def evaluate(condition):
        calls.append(condition)
        return copy.deepcopy(rows)

    before = runner.measure_before_update(evaluate, {"replay_atol": 1e-5, "replay_rtol": 1e-5})
    assert calls == ["correct", "correct", "zero_visual", "wrong_visual"]
    assert set(before) == set(runner.MEASUREMENT_ORDER)
    assert "correct_replay" in before
    after = {c: before[c] for c in runner.CONDITIONS}
    result = runner.summarize(
        {a: {"before": before, "after": after} for a in runner.ARMS},
        {"replay_atol": 1e-5, "replay_rtol": 1e-5},
    )
    assert result["arms"]["control"]["delta"] == 0.0


def test_real_pre_update_path_rejects_bad_replay_before_training():
    rows = measurements()["control"]["before"]["correct"]
    calls = []

    def evaluate(condition):
        result = copy.deepcopy(rows)
        calls.append(condition)
        if len(calls) == 2:
            result[0]["matrix"][0][0] += 0.1
        return result

    with pytest.raises(ValueError, match="baseline replay differs"):
        runner.measure_before_update(evaluate, {"replay_atol": 1e-5, "replay_rtol": 1e-5})

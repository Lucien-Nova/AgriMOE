"""Safety fixtures only: no real cache, references, CUDA calls or model forward."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn

from agrimoe.data import VisionLanguageSample
from agrimoe.data.semantics import AgriculturalSemantics
from agrimoe.data.stage2 import Stage2Sample
from scripts import tune_agrimoe_adaptation_warmup_dev as runner

UUID = "GPU-01234567-89ab-cdef-0123-456789abcdef"


@pytest.fixture(autouse=True)
def forbid_cuda(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("GPU/model execution is forbidden in these fixtures")

    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", forbidden)
    from scripts import run_agrimoe_track_b

    monkeypatch.setattr(run_agrimoe_track_b, "build_model", forbidden)


@pytest.fixture
def config(tmp_path):
    return {
        "schema_version": 1,
        "experiment": "track_b_epoch1_adaptation_warmup",
        "seed": runner.SEED,
        "parent_policy": "formal_seed20260911_epoch1_parameters",
        "optimizer_policy": "fresh_adamw_both_arms_no_moment_restore",
        "allowed_splits": ["train", "calibration"],
        "sealed_test_used": False,
        "retained_used": False,
        "budget": dict(runner.BUDGET),
        "input_sha256": {key: "a" * 64 for key in runner.FILES},
        "qwen_sha256": {key: "b" * 64 for key in runner.QWEN_FILES},
        "train_id_sha256": [f"{n:064x}" for n in range(4096)],
        "calibration_id_sha256": [f"{n:064x}" for n in range(4096, 4352)],
        "output_dir": str(tmp_path / "outputs/agrimoe_warmup_dev_fixture"),
        "resource": {
            "gpu_uuid": UUID,
            "exclusive_authorized": True,
            "owner_pid_policy": "this_process_only",
            "hardware_compute_mode": "Exclusive_Process",
        },
        "acceptance": {
            "max_calibration_f1_drop": 0.01,
            "continue_f1_gain": 0.01,
            "gradient_window_updates": 8,
        },
    }


def validate(config):
    config["input_sha256"]["cache"] = runner.CACHE_SHA
    runner.validate_registration(config, Path(config["output_dir"]), UUID)


def test_registration_accepts_complete_fixed_contract(config):
    validate(config)


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", 20260912),
        ("parent_policy", "w35"),
        ("optimizer_policy", "restored_moments"),
        ("allowed_splits", ["train", "test"]),
        ("allowed_splits", ["train", "retained"]),
        ("sealed_test_used", True),
        ("retained_used", True),
    ],
)
def test_registration_rejects_experiment_substitution(config, field, value):
    config[field] = value
    with pytest.raises(ValueError):
        validate(config)


@pytest.mark.parametrize("key", list(runner.BUDGET))
def test_every_budget_dimension_is_locked(config, key):
    config["budget"][key] += 1
    with pytest.raises(ValueError, match="budget"):
        validate(config)


@pytest.mark.parametrize(
    "change", ["no_ids", "duplicate", "overlap", "unknown_field", "gpu_unapproved", "output"]
)
def test_registration_fails_closed(config, change):
    if change == "no_ids":
        config["calibration_id_sha256"] = []
    elif change == "duplicate":
        config["calibration_id_sha256"][1] = config["calibration_id_sha256"][0]
    elif change == "overlap":
        config["calibration_id_sha256"][0] = config["train_id_sha256"][0]
    elif change == "unknown_field":
        config["references"] = "forbidden"
    elif change == "gpu_unapproved":
        config["resource"]["exclusive_authorized"] = False
    else:
        config["output_dir"] += "_different"
    with pytest.raises(ValueError):
        config["input_sha256"]["cache"] = runner.CACHE_SHA
        runner.validate_registration(
            config, Path(config["output_dir"]).with_name("agrimoe_warmup_dev_fixture"), UUID
        )


def test_learning_rates_are_the_only_arm_factor():
    for update in range(1, 33):
        control = runner.learning_rates(update, "control")
        warm = runner.learning_rates(update, "warmup8")
        assert control["bridge"] == warm["bridge"] == 1e-5
        assert control["lora"] == 1e-5 and control["moe"] == 1e-4
        factor = min(update / 8, 1.0)
        assert warm["lora"] == control["lora"] * factor
        assert warm["moe"] == control["moe"] * factor
        if update >= 8:
            assert warm == control
    with pytest.raises(ValueError):
        runner.learning_rates(33, "control")


class NoForwardModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bridge = nn.Parameter(torch.tensor([1.0, 2.0]))
        self.frozen = nn.Parameter(torch.tensor([3.0]), requires_grad=False)
        self.decoder = nn.Module()
        self.decoder.lora_A = nn.Parameter(torch.tensor([0.5, 0.25]))
        self.decoder.mlp = nn.Module()
        self.decoder.mlp.router = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.decoder.mlp.router.weight.fill_(0.125)

    def forward(self, *args, **kwargs):
        raise AssertionError("No CPU or GPU forward is allowed")


def checkpoint_payload(model):
    return {
        "next_epoch": 1,
        "trainable_model": {
            key: value.detach().clone()
            for key, value in model.named_parameters()
            if value.requires_grad
        },
        "trainer_state": {
            "global_optimizer_updates": 188,
            "sealed_test_forward_count": 0,
            "history": [
                {
                    "epoch": 1,
                    "phase": "bridge_warmup",
                    "sample_exposures": 23999,
                    "optimizer_updates": 188,
                }
            ],
        },
    }


def test_epoch1_real_zero_based_schema_and_no_moments(tmp_path):
    payload = checkpoint_payload(NoForwardModel())
    path = tmp_path / "checkpoint.pt"
    torch.save(payload, path)
    restored = runner.load_epoch1(path)
    assert restored["next_epoch"] == 1
    assert restored["trainer_state"]["global_optimizer_updates"] == 188
    payload["next_epoch"] = 2
    torch.save(payload, path)
    with pytest.raises(ValueError, match="epoch1"):
        runner.load_epoch1(path)


@pytest.mark.parametrize("change", ["optimizer", "history", "nan", "exposures"])
def test_bad_checkpoint_rejected_before_model_build(tmp_path, change):
    payload = checkpoint_payload(NoForwardModel())
    if change == "optimizer":
        payload["optimizer"] = {}
    elif change == "history":
        payload["trainer_state"]["history"] = []
    elif change == "exposures":
        payload["trainer_state"]["history"][0]["sample_exposures"] = 4096
    else:
        payload["trainable_model"]["bridge"][0] = float("nan")
    path = tmp_path / "checkpoint.pt"
    torch.save(payload, path)
    with pytest.raises(ValueError):
        runner.load_epoch1(path)


def test_both_arms_restore_identical_parameters_and_fresh_adamw():
    parent = checkpoint_payload(NoForwardModel())
    starts = []
    for _ in range(2):
        model = NoForwardModel()
        with torch.no_grad():
            model.bridge.fill_(9.0)
        optimizer, names, checkpoint_names = runner.restore_and_optimizer(model, parent)
        assert not optimizer.state
        assert tuple(g["name"] for g in optimizer.param_groups) == runner.ROLES
        for g in optimizer.param_groups:
            assert g["betas"] == (0.9, 0.999) and g["eps"] == 1e-8 and g["weight_decay"] == 0.01
        starts.append(
            {
                name: p.detach().clone()
                for name, p in model.named_parameters()
                if name in checkpoint_names
            }
        )
        assert not model.frozen.requires_grad
        assert set(names) == set(runner.ROLES)
    assert all(torch.equal(starts[0][key], starts[1][key]) for key in starts[0])


@pytest.mark.parametrize("change", ["missing", "shape", "dtype", "unregistered"])
def test_inexact_topology_fails_closed(change):
    model = NoForwardModel()
    parent = checkpoint_payload(model)
    if change == "missing":
        parent["trainable_model"].pop("bridge")
    elif change == "shape":
        parent["trainable_model"]["bridge"] = torch.ones(3)
    elif change == "dtype":
        parent["trainable_model"]["bridge"] = torch.ones(2, dtype=torch.float64)
    else:
        model.frozen.requires_grad_(True)
    with pytest.raises(ValueError):
        runner.restore_and_optimizer(model, parent)


def test_injected_finite_gradients_produce_role_clip_update_audit(monkeypatch):
    model = NoForwardModel()
    optimizer, names, _ = runner.restore_and_optimizer(model, checkpoint_payload(model))
    for group in optimizer.param_groups:
        group["lr"] = runner.learning_rates(1, "warmup8")[group["name"]]
        for p in group["params"]:
            p.grad = torch.full_like(p, 2.0)

    def synthetic_step():
        # Audit fixture only: no real optimizer step, loss, backward or training.
        with torch.no_grad():
            for group in optimizer.param_groups:
                for parameter in group["params"]:
                    parameter.add_(-group["lr"] * parameter.grad)
                    optimizer.state[parameter] = {"step": torch.tensor(1.0)}

    monkeypatch.setattr(optimizer, "step", synthetic_step)
    audit = runner.audited_step(model, optimizer, names)
    assert audit["clipped"] and audit["preclip_global_norm"] > 1
    assert optimizer.state  # Synthetic finite state, never restored moments.
    for role in runner.ROLES:
        assert audit["roles"][role]["update_parameter_ratio"] > 0
        assert audit["roles"][role]["gradient_tensors"] > 0
    assert all(p.grad is None for p in model.parameters())
    assert torch.equal(model.frozen, torch.tensor([3.0]))


@pytest.mark.parametrize("bad", ["nan", "inf", "zero", "missing"])
def test_bad_gradient_never_steps(bad, monkeypatch):
    model = NoForwardModel()
    optimizer, names, _ = runner.restore_and_optimizer(model, checkpoint_payload(model))
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.ones_like(p)
    model.bridge.grad = (
        None
        if bad == "missing"
        else torch.full_like(
            model.bridge, {"nan": float("nan"), "inf": float("inf"), "zero": 0.0}.get(bad, 0.0)
        )
    )
    monkeypatch.setattr(optimizer, "step", lambda: pytest.fail("unsafe step"))
    with pytest.raises((ValueError, FloatingPointError)):
        runner.audited_step(model, optimizer, names)


@pytest.fixture(scope="module")
def cache_fixture():
    base = Stage2Sample(
        "cddm::0",
        torch.zeros(1, 256),
        torch.zeros(1, dtype=torch.long),
        AgriculturalSemantics(task_id=0),
        text_embedding=torch.zeros(2048),
    )

    def sample(index, split):
        prefix = "cddm" if index % 2 == 0 else "plantexpertvqa"
        stage2 = replace(
            base,
            sample_id=f"{prefix}::{split}-{index:05d}",
            semantics=AgriculturalSemantics(task_id=index % 4),
        )
        return VisionLanguageSample(stage2, "fixture question", "fixture answer")

    return {
        "format_version": 1,
        "provenance": {"selection": {"sealed_test_used": False}},
        "train": [sample(n, "train") for n in range(23999)],
        "calibration": [sample(n, "calibration") for n in range(2283)],
    }


def test_selected_data_budget_order_strata_and_id_hashes(cache_fixture):
    train, calibration = runner.select_data(cache_fixture)
    again = runner.select_data(cache_fixture)
    assert len(train) == 4096 and len(calibration) == 256
    assert [runner.id_digest(s) for s in train] == [runner.id_digest(s) for s in again[0]]
    assert [runner.id_digest(s) for s in calibration] == [runner.id_digest(s) for s in again[1]]
    assert {runner.stratum(s) for s in calibration} == {
        runner.stratum(s) for s in cache_fixture["calibration"]
    }
    assert all(len(runner.id_digest(s)) == 64 for s in calibration)
    changed_answer = replace(calibration[0], answer="different fixture answer")
    assert runner.id_digest(changed_answer) == runner.id_digest(calibration[0])


@pytest.mark.parametrize(
    "change", ["test", "retained", "duplicate", "overlap", "count", "task", "dataset"]
)
def test_data_contract_rejects_unsafe_inputs(cache_fixture, change):
    cache = dict(cache_fixture)
    if change in {"test", "retained"}:
        cache[change] = []
    elif change == "count":
        cache["train"] = cache["train"][:4096]
    else:
        cache["calibration"] = list(cache["calibration"])
        if change == "duplicate":
            cache["calibration"][1] = cache["calibration"][0]
        elif change == "overlap":
            cache["calibration"][0] = cache["train"][0]
        elif change == "task":
            old = cache["calibration"][0]
            cache["calibration"][0] = replace(
                old, stage2=replace(old.stage2, semantics=AgriculturalSemantics())
            )
        else:
            old = cache["calibration"][0]
            cache["calibration"][0] = replace(
                old, stage2=replace(old.stage2, sample_id="other::fixture")
            )
    with pytest.raises(ValueError):
        runner.select_data(cache)


def test_gpu_exclusivity_gate_no_gpu_queries_in_fixture(monkeypatch):
    monkeypatch.setattr(runner, "gpu_processes", lambda _: {runner.os.getpid()})
    runner.assert_exclusive(UUID)
    with pytest.raises(ValueError, match="exclusive"):
        runner.assert_exclusive(UUID, initial=True)
    monkeypatch.setattr(runner, "gpu_processes", lambda _: {runner.os.getpid(), 999999})
    with pytest.raises(ValueError, match="exclusive"):
        runner.assert_exclusive(UUID)


def test_uuid_environment_gate_precedes_any_query(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setattr(runner, "gpu_processes", lambda _: pytest.fail("must not query GPU"))
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        with runner.exclusive_gpu(UUID):
            pytest.fail("must not allocate")


def test_path_allowlist_precedes_hashing_forbidden_files(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    for path in (
        tmp_path / "outputs/confirmation_references.json",
        tmp_path / "configs/development/retained.json",
        tmp_path / "configs/formal/test.json",
    ):
        with pytest.raises(ValueError):
            runner.safe_registration_path(path)
    allowed = tmp_path / "configs/development/warmup_fixture.json"
    assert runner.safe_registration_path(allowed) == allowed
    out = tmp_path / "outputs/agrimoe_warmup_dev_fixture"
    out.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        runner.new_output(out)
    link = tmp_path / "configs/development/warmup_link.json"
    link.parent.mkdir(parents=True)
    link.symlink_to(tmp_path / "forbidden.json")
    with pytest.raises(ValueError, match="symlink"):
        runner.safe_registration_path(link)


def test_main_validate_does_not_build_forward_or_write_output(
    tmp_path, config, monkeypatch, capsys
):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    config["input_sha256"]["cache"] = runner.CACHE_SHA
    checkpoint = tmp_path / runner.FILES["checkpoint"]
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"synthetic checkpoint existence sentinel")
    path = tmp_path / "configs/development/warmup_fixture.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(config))
    monkeypatch.setattr(runner, "checked_inputs", lambda _: ({}, {}))
    monkeypatch.setattr(runner, "load_epoch1", lambda _: {})
    monkeypatch.setattr(runner, "registered_data", lambda *args: ([], []))
    # Keep the actual no-model validation/CLI gates, stub only file/data reads.
    monkeypatch.setattr(runner, "checked_inputs", lambda _: ({"checkpoint": Path("fixture")}, {}))
    runner.main(
        [
            "--mode",
            "validate",
            "--config",
            str(path),
            "--config-sha256",
            runner.digest(path),
            "--output-dir",
            config["output_dir"],
            "--gpu-uuid",
            UUID,
        ]
    )
    assert "VALIDATED_NO_MODEL_BUILD_OR_FORWARD" in capsys.readouterr().out
    assert not Path(config["output_dir"]).exists()


def test_comparison_is_diagnostic_not_formal_claim():
    control = {"calibration": {"macro_dataset_task_token_f1": 0.4}, "max_preclip_norm_first8": 4.0}
    warmup = {"calibration": {"macro_dataset_task_token_f1": 0.42}, "max_preclip_norm_first8": 3.0}
    result = runner.compare(control, warmup)
    assert result["diagnostic_gate_pass"] and result["worth_continuing"]
    assert result["formal_improvement_claim"] is False
    warmup["max_preclip_norm_first8"] = 5.0
    assert runner.compare(control, warmup)["diagnostic_gate_pass"] is False


def test_missing_epoch1_precedes_config_hash_or_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "digest", lambda _: pytest.fail("must not hash any input"))
    monkeypatch.setattr(runner, "gpu_processes", lambda _: pytest.fail("must not query GPU"))
    with pytest.raises(FileNotFoundError, match="register a new fit plan"):
        runner.main(
            [
                "--config",
                str(tmp_path / "configs/development/fixture.json"),
                "--config-sha256",
                "a" * 64,
                "--output-dir",
                str(tmp_path / "outputs/agrimoe_warmup_dev_fixture"),
                "--gpu-uuid",
                UUID,
            ]
        )


def test_cli_defaults_to_validate():
    args = runner.parse_args(
        [
            "--config",
            "fixture.json",
            "--config-sha256",
            "a" * 64,
            "--output-dir",
            "fixture",
            "--gpu-uuid",
            UUID,
        ]
    )
    assert args.mode == "validate" and args.authorize_gpu_uuid is None


@pytest.mark.parametrize(
    "row", ["5, GPU-other, Exclusive_Process, 0, 0", f"5, {UUID}, Exclusive_Process, N/A, 0",],
)
def test_gpu_inventory_rejects_unverifiable_or_protected_resource(row):
    with pytest.raises(ValueError):
        runner.validate_gpu_inventory(UUID, [row])


@pytest.mark.parametrize("index", [2, 3, 5, 7])
@pytest.mark.parametrize("mode", ["Default", "Exclusive_Process"])
def test_gpu_inventory_accepts_authorized_hardware_fixture(index, mode):
    runner.validate_gpu_inventory(UUID, [f"{index}, {UUID}, {mode}, 18, 0"])


def test_run_requires_separate_authorization_before_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    checkpoint = tmp_path / runner.FILES["checkpoint"]
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"synthetic existence sentinel")
    monkeypatch.setattr(
        runner, "digest", lambda _: pytest.fail("must not hash before authorization")
    )
    with pytest.raises(ValueError, match="explicit GPU UUID authorization"):
        runner.main(
            [
                "--mode",
                "run",
                "--config",
                str(tmp_path / "configs/development/fixture.json"),
                "--config-sha256",
                "a" * 64,
                "--output-dir",
                str(tmp_path / "outputs/agrimoe_warmup_dev_fixture"),
                "--gpu-uuid",
                UUID,
            ]
        )


@pytest.mark.parametrize(
    "row,pids",
    [
        (f"5, {UUID}, Exclusive_Process, 0, 0", ""),
        (f"5, {UUID}, Exclusive_Process, 900, 25", "12345"),
    ],
)
def test_gpu_query_uses_only_readonly_inventory_with_timeout(monkeypatch, row, pids):
    from types import SimpleNamespace

    calls = []

    def synthetic_query(command, **kwargs):
        calls.append(command)
        assert kwargs["timeout"] == 15 and kwargs["check"] is True
        assert command[0] == "nvidia-smi" and command[1] == f"--id={UUID}"
        assert all(not item.startswith(("--compute-mode", "-c", "--gpu-reset")) for item in command)
        return SimpleNamespace(stdout=pids if "--query-compute-apps=pid" in command else row)

    monkeypatch.setattr(runner.subprocess, "run", synthetic_query)
    assert runner.gpu_processes(UUID) == ({12345} if pids else set())
    assert len(calls) == 2


@pytest.mark.parametrize(
    "row,pids",
    [
        (f"5, {UUID}, Exclusive_Process, 100, 0", ""),
        (f"5, {UUID}, Exclusive_Process, 0, 2", ""),
        (f"5, {UUID}, Exclusive_Process, 0, 0", "N/A"),
    ],
)
def test_initial_gpu_resources_or_unverifiable_processes_fail_closed(monkeypatch, row, pids):
    from types import SimpleNamespace

    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda command, **kwargs: SimpleNamespace(
            stdout=pids if "--query-compute-apps=pid" in command else row
        ),
    )
    with pytest.raises(ValueError):
        runner.gpu_processes(UUID)


@pytest.mark.parametrize("change", ["zero_update", "nonfinite_parameter", "nonfinite_state"])
def test_synthetic_poststep_corruption_is_rejected(monkeypatch, change):
    model = NoForwardModel()
    optimizer, names, _ = runner.restore_and_optimizer(model, checkpoint_payload(model))
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.grad = torch.ones_like(parameter)

    def synthetic_step():
        with torch.no_grad():
            if change == "zero_update":
                return
            for group in optimizer.param_groups:
                for parameter in group["params"]:
                    parameter.add_(0.01)
            if change == "nonfinite_parameter":
                model.bridge.fill_(float("nan"))
            else:
                optimizer.state[model.bridge] = {"exp_avg": torch.tensor(float("inf"))}

    monkeypatch.setattr(optimizer, "step", synthetic_step)
    with pytest.raises((ValueError, FloatingPointError)):
        runner.audited_step(model, optimizer, names)


def test_config_sha_mismatch_stops_before_other_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    checkpoint = tmp_path / runner.FILES["checkpoint"]
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"synthetic existence sentinel")
    path = tmp_path / "configs/development/warmup_fixture.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    monkeypatch.setattr(
        runner, "checked_inputs", lambda _: pytest.fail("must stop before reading inputs")
    )
    with pytest.raises(ValueError, match="registration SHA mismatch"):
        runner.main(
            [
                "--config",
                str(path),
                "--config-sha256",
                "a" * 64,
                "--output-dir",
                str(tmp_path / "outputs/agrimoe_warmup_dev_fixture"),
                "--gpu-uuid",
                UUID,
            ]
        )

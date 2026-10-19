from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

# Some host environments install an unrelated regular package named "scripts".
RUNNER_PATH = Path(__file__).resolve().parents[1] / "scripts/tune_agrimoe_replay_protected_dev.py"
SPEC = importlib.util.spec_from_file_location("replay_protected_runner", RUNNER_PATH)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


@pytest.fixture
def config(tmp_path):
    path = runner.ROOT / "configs/development/agrimoe_replay_protected_pilot_20261012_v1.json"
    value = json.loads(path.read_text())
    value["outputs"]["run_dir"] = str(tmp_path / "new_pilot")
    return value


def test_registered_config_passes(config):
    runner.validate(config)
    assert sum(config["mixtures"][runner.ARMS[0]].values()) == 8192
    assert sum(config["mixtures"][runner.ARMS[1]].values()) == 8192


@pytest.mark.parametrize("key,value", [
    ("updates_per_arm", 32), ("global_train_exposures_per_arm", 4096),
    ("world_size", 1), ("per_rank_micro_batch", 4), ("gradient_accumulation", 64),
    ("global_effective_batch", 256), ("max_grad_norm", 0.5),
    ("top_decoder_unfrozen", True), ("architecture", "dense"), ("router_noise", 0.01),
    ("trainable_roles", ["bridge", "lora"]),
    ("learning_rates", {"bridge": 1e-4, "lora": 1e-5, "moe": 1e-4}),
    ("task_id_policy", "alias_to_zero"),
])
def test_training_contract_drift(config, key, value):
    config["training"][key] = value
    with pytest.raises(ValueError, match="training budget"):
        runner.validate(config)


@pytest.mark.parametrize("key", ["maximum_accepted_updates_total", "maximum_accepted_exposures_total"])
def test_total_budget_drift(config, key):
    config["budget"][key] += 1
    with pytest.raises(ValueError, match="Total pilot budget"):
        runner.validate(config)


def test_automatic_fullscale_rejected(config):
    config["budget"]["automatic_fullscale_training"] = True
    with pytest.raises(ValueError):
        runner.validate(config)


@pytest.mark.parametrize("arm", runner.ARMS)
def test_exact_mixture_even_when_total_is_preserved(config, arm):
    config["mixtures"][arm]["CDDM"] -= 1
    config["mixtures"][arm]["PlantExpertVQA"] += 1
    with pytest.raises(ValueError, match="mixture"):
        runner.validate(config)


@pytest.mark.parametrize("key,value", [
    ("parameter_updates_from", ["development"]), ("model_selection_from", ["test"]),
    ("retained_or_test_forwards", 1), ("formal_test_forwards", 1),
    ("plantdoc_confirmation_forwards", 1), ("plantdoc_references_read", True),
    ("automatic_test_after_training", True),
])
def test_boundary_drift(config, key, value):
    config["data_boundary"][key] = value
    with pytest.raises(ValueError, match="Train-only"):
        runner.validate(config)


@pytest.mark.parametrize("key,value", [
    ("physical_gpu_indices", [1, 2]), ("gpu_uuids", list(reversed(runner.GPU_UUIDS))),
    ("memory_fraction", 0.65), ("minimum_free_memory_mib_per_gpu_before_load", 29999),
    ("gpu5_is_shared", False), ("do_not_signal_foreign_processes", False),
    ("launcher", "single_gpu"),
])
def test_resource_drift(config, key, value):
    config["resources"][key] = value
    with pytest.raises(ValueError, match="GPU authorization"):
        runner.validate(config)


@pytest.mark.parametrize("key,value", [
    ("status", "AGRIMOE_BALANCED_EXPANSION_PILOT_PREREGISTERED"), ("schema_version", 2),
    ("arms", list(reversed(runner.ARMS))),
])
def test_registration_drift(config, key, value):
    config[key] = value
    with pytest.raises(ValueError):
        runner.validate(config)


@pytest.mark.parametrize("key,value", [
    ("policy", "restore_old_control"), ("optimizer_policy", "restore_adamw_moments"),
])
def test_parent_policy_drift(config, key, value):
    config["parent"][key] = value
    with pytest.raises(ValueError, match="parent/fresh optimizer"):
        runner.validate(config)


def test_refuse_existing_output(config):
    output = Path(config["outputs"]["run_dir"])
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("another worker's output")
    with pytest.raises(FileExistsError):
        runner.validate(config)
    assert sentinel.read_text() == "another worker's output"


def test_refuse_old_output_and_dangling_symlink(config, tmp_path):
    config["outputs"]["run_dir"] = "outputs/agrimoe_balanced_expansion_pilot_20261012_v1"
    with pytest.raises(ValueError, match="new run directory"):
        runner.validate(config)
    output = tmp_path / "dangling"
    output.symlink_to(tmp_path / "missing", target_is_directory=True)
    config["outputs"]["run_dir"] = str(output)
    with pytest.raises(FileExistsError):
        runner.validate(config)


def test_disjoint_complete_8192_global_schedule():
    combined = []
    for update in range(1, 65):
        ranks = [
            [index for micro in range(32) for index in runner.micro_indices(update, micro, rank)]
            for rank in range(2)
        ]
        assert len(ranks[0]) == len(ranks[1]) == 64
        assert not set(ranks[0]) & set(ranks[1])
        assert sorted(ranks[0] + ranks[1]) == list(range((update - 1) * 128, update * 128))
        for rank in range(2):
            for micro in range(32):
                old, second = runner.micro_indices(update, micro, rank)
                assert old % 2 == 0 and second == old + 1
        combined.extend(ranks[0] + ranks[1])
    assert len(set(combined)) == 8192
    assert sorted(combined) == list(range(8192))


@pytest.mark.parametrize("coordinates", [(0, 0, 0), (65, 0, 0), (1, -1, 0),
                                          (1, 32, 0), (1, 0, -1), (1, 0, 2)])
def test_invalid_coordinates(coordinates):
    with pytest.raises(ValueError):
        runner.micro_indices(*coordinates)


@pytest.mark.parametrize("kwargs", [{"world_size": 0}, {"micro_batch": 0}, {"accumulation": 0}])
def test_invalid_batch_dimensions(kwargs):
    with pytest.raises(ValueError):
        runner.micro_indices(1, 0, 0, **kwargs)


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16", "float16", "int64", "bool"])
def test_parameter_fingerprint_handles_scalars(dtype_name):
    import torch

    scalar = torch.tensor(1, dtype=getattr(torch, dtype_name))
    assert runner.tensor_bytes(scalar) == runner.tensor_bytes(scalar.reshape(1))
    assert len(runner.tensor_bytes(scalar)) == scalar.element_size()
    assert runner.parameter_fingerprint({"a": scalar}, ["a"]) == runner.parameter_fingerprint(
        {"a": scalar.reshape(1)}, ["a"]
    )


def test_parameter_fingerprint_noncontiguous_and_order():
    import torch

    matrix = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4).T
    assert runner.tensor_bytes(matrix) == runner.tensor_bytes(matrix.contiguous())
    parameters = {"matrix": matrix, "scalar": torch.tensor(1.0)}
    original = runner.parameter_fingerprint(parameters, ["matrix", "scalar"])
    assert original == runner.parameter_fingerprint(parameters, ["scalar", "matrix"])
    parameters["scalar"] += 1
    assert original != runner.parameter_fingerprint(parameters, parameters)


def test_synchronized_fingerprint_detects_rank_divergence():
    import torch

    parameters = {"scalar": torch.tensor(1.0, dtype=torch.bfloat16)}

    def gather_equal(output, fingerprint):
        output[:] = [fingerprint, fingerprint]

    def gather_divergent(output, fingerprint):
        output[:] = [fingerprint, "different"]

    expected = runner.parameter_fingerprint(parameters, parameters)
    assert runner.synchronized_fingerprint(
        SimpleNamespace(all_gather_object=gather_equal), parameters, parameters
    ) == expected
    with pytest.raises(RuntimeError, match="diverged"):
        runner.synchronized_fingerprint(
            SimpleNamespace(all_gather_object=gather_divergent), parameters, parameters
        )


@dataclass(frozen=True)
class Semantics:
    task_id: int | None


@dataclass(frozen=True)
class Stage:
    semantics: Semantics


@dataclass(frozen=True)
class Sample:
    stage2: Stage
    question: str = "question"
    answer: str = "answer"


@pytest.mark.parametrize("task_id", [-1, 6, 12])
def test_missing_task_compatibility_without_alias(task_id):
    sample = Sample(Stage(Semantics(task_id)))
    repaired = runner.compatible_task_sample(sample)
    assert repaired.stage2.semantics.task_id is None
    assert sample.stage2.semantics.task_id == task_id
    assert repaired.question == sample.question and repaired.answer == sample.answer


@pytest.mark.parametrize("task_id", [None, 0, 5])
def test_supported_task_sample_is_unchanged(task_id):
    sample = Sample(Stage(Semantics(task_id)))
    assert runner.compatible_task_sample(sample) is sample


@pytest.fixture
def pack_and_audit(config):
    pack = {arm: [None] * 8192 for arm in runner.ARMS}
    audit = {
        "passed": True, "config_sha256": "registered", "pack_sha256": "pack_hash",
        "counts": {
            arm: {"total": 8192, "datasets": deepcopy(config["mixtures"][arm]),
                  "unique_visual_groups": 4096 if arm == runner.ARMS[0] else 8192}
            for arm in runner.ARMS
        },
        "original_stream_unchanged_in_both_arms": True,
        "boundary": {"partition": "train", "model_forwards": 0, "reference_files_opened": 0},
    }
    return pack, audit


def test_pack_registration(config, pack_and_audit):
    pack, audit = pack_and_audit
    runner.validate_pack(pack, audit, config, "registered", "pack_hash")


@pytest.mark.parametrize("key,value", [
    ("passed", False), ("config_sha256", "old_config"), ("pack_sha256", "different"),
    ("original_stream_unchanged_in_both_arms", False),
    ("boundary", {"partition": "test", "model_forwards": 0, "reference_files_opened": 0}),
])
def test_pack_audit_drift(config, pack_and_audit, key, value):
    pack, audit = pack_and_audit
    audit[key] = value
    with pytest.raises(ValueError):
        runner.validate_pack(pack, audit, config, "registered", "pack_hash")


@pytest.mark.parametrize("arm", runner.ARMS)
def test_pack_budget_drift(config, pack_and_audit, arm):
    pack, audit = pack_and_audit
    pack[arm].pop()
    with pytest.raises(ValueError, match="arm/count"):
        runner.validate_pack(pack, audit, config, "registered", "pack_hash")


@pytest.mark.parametrize("key,value", [("total", 4096), ("datasets", {}), ("unique_visual_groups", 1)])
def test_pack_counts_drift(config, pack_and_audit, key, value):
    pack, audit = pack_and_audit
    audit["counts"][runner.ARMS[1]][key] = value
    with pytest.raises(ValueError, match="mixture/count"):
        runner.validate_pack(pack, audit, config, "registered", "pack_hash")


def test_runtime_optimizer_groups_match(config):
    groups = [{"name": role, "lr": lr} for role, lr in runner.LEARNING_RATES.items()]
    active = {role: [role + ".parameter"] for role in runner.LEARNING_RATES}
    runner.validate_optimizer_groups(groups, active, config)
    groups[0]["lr"] *= 2
    with pytest.raises(ValueError, match="Runtime"):
        runner.validate_optimizer_groups(groups, active, config)


@pytest.mark.parametrize("change", ["missing", "empty", "duplicate"])
def test_runtime_optimizer_roles_drift(config, change):
    groups = [{"name": role, "lr": lr} for role, lr in runner.LEARNING_RATES.items()]
    active = {role: [role + ".parameter"] for role in runner.LEARNING_RATES}
    if change == "missing":
        active.pop("moe")
    elif change == "empty":
        active["moe"] = []
    else:
        groups.append(groups[0])
    with pytest.raises(ValueError):
        runner.validate_optimizer_groups(groups, active, config)


def test_resource_check_uses_authorized_indices_and_threshold(config, monkeypatch):
    def nvidia_smi(command, **kwargs):
        assert "--query-gpu=index,uuid,memory.free" in command
        return f"1, {runner.GPU_UUIDS[0]}, 30000\n5, {runner.GPU_UUIDS[1]}, 31000\n"

    monkeypatch.setattr(runner.subprocess, "check_output", nvidia_smi)
    assert runner.resource_check(config)[runner.GPU_UUIDS[0]] == 30000


@pytest.mark.parametrize("wrong_mapping", [False, True])
def test_resource_check_rejects_low_memory_or_mapping(config, monkeypatch, wrong_mapping):
    index = 2 if wrong_mapping else 1
    output = f"{index}, {runner.GPU_UUIDS[0]}, 29999\n5, {runner.GPU_UUIDS[1]}, 31000\n"
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *args, **kwargs: output)
    with pytest.raises(PermissionError if wrong_mapping else RuntimeError):
        runner.resource_check(config)


def test_contract_audit_identity_and_binding(tmp_path):
    path = tmp_path / "contract_audit.json"
    runner.write_json(path, {"passed": True, "config_sha256": "registered"})
    checksum = runner.digest(path)
    identity = runner.contract_audit_identity(path, checksum, "registered")
    assert identity == {"path": str(path.resolve()), "sha256": checksum}
    with pytest.raises(ValueError, match="bind"):
        runner.contract_audit_identity(path, checksum, "other_registration")
    with pytest.raises(ValueError, match="identity"):
        runner.contract_audit_identity(path, "wrong_hash", "registered")
    runner.write_json(path, {"passed": False, "config_sha256": "registered"})
    with pytest.raises(ValueError, match="pass"):
        runner.contract_audit_identity(path, runner.digest(path), "registered")


@pytest.mark.parametrize("path,checksum", [(None, None), (Path("unused"), None), (None, "hash")])
def test_run_requires_sealed_contract_audit(path, checksum):
    with pytest.raises(ValueError, match="sealed"):
        runner.contract_audit_identity(path, checksum, "registered")


def test_validate_main_is_cpu_only(config, tmp_path, monkeypatch, capsys):
    path = tmp_path / "config.json"
    runner.write_json(path, config)
    monkeypatch.setattr("sys.argv", ["runner", "--config", str(path),
                                     "--config-sha256", runner.digest(path)])
    monkeypatch.setattr(runner, "checked", lambda spec: tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("validate must not initialize CUDA or invoke nvidia-smi")

    monkeypatch.setattr(runner.subprocess, "check_output", forbidden)
    import torch
    monkeypatch.setattr(torch.cuda, "set_device", forbidden)
    runner.main()
    assert json.loads(capsys.readouterr().out)["status"] == "DDP_CONFIGURATION_PASS"


def test_old_resume_cli_is_not_supported(monkeypatch):
    monkeypatch.setattr("sys.argv", ["runner", "--config", "unused", "--config-sha256", "hash",
                                     "--resume-amendment", "unused"])
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 2


def test_synchronized_gradient_fingerprint_handles_scalar_and_missing_gradients():
    import torch

    scalar = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.bfloat16))
    unused = torch.nn.Parameter(torch.zeros(2))
    scalar.grad = torch.tensor(0.5, dtype=torch.bfloat16)
    parameters = {"scalar": scalar, "unused": unused}

    def gather(output, fingerprint):
        output[:] = [fingerprint, fingerprint]

    distributed = SimpleNamespace(all_gather_object=gather)
    assert runner.synchronized_gradient_fingerprint(
        distributed, parameters, parameters
    ) == runner.parameter_fingerprint({"scalar": scalar.grad}, ["scalar"])

    def diverge(output, fingerprint):
        output[:] = [fingerprint, "other_gradient"]

    with pytest.raises(RuntimeError, match="preclip gradients diverged"):
        runner.synchronized_gradient_fingerprint(
            SimpleNamespace(all_gather_object=diverge), parameters, parameters
        )


def test_visual_token_count_excludes_padding_not_sample_text_mask():
    import torch

    batch = SimpleNamespace(stage2=SimpleNamespace(
        visual_mask=torch.tensor([[True, True, False], [True, False, False]]),
        text_mask=torch.tensor([True, True]),
    ))
    assert runner.input_visual_token_count(batch) == 3
    assert "not equal text tokens or FLOPs" in runner.TOKEN_CAVEAT


def test_run_without_contract_audit_rejected_before_cuda(config, tmp_path, monkeypatch, amendment):
    import torch

    path = tmp_path / "config.json"
    runner.write_json(path, config)
    amendment_path, document = amendment
    document["config_sha256"] = runner.digest(path)
    runner.write_json(amendment_path, document)
    monkeypatch.setattr("sys.argv", ["runner", "--config", str(path), "--config-sha256",
                                     runner.digest(path), "--mode", "run", "--training-amendment",
                                     str(amendment_path), "--training-amendment-sha256",
                                     runner.digest(amendment_path)])

    def forbidden(*args, **kwargs):
        pytest.fail("An unsealed run must not touch CUDA")

    monkeypatch.setattr(torch.cuda, "set_device", forbidden)
    with pytest.raises(ValueError, match="sealed passing contract audit"):
        runner.main()


def test_contract_audit_symlink_rejected(tmp_path):
    path = tmp_path / "audit.json"
    runner.write_json(path, {"passed": True, "config_sha256": "registered"})
    alias = tmp_path / "alias.json"
    alias.symlink_to(path)
    with pytest.raises(ValueError, match="identity"):
        runner.contract_audit_identity(alias, runner.digest(path), "registered")


def test_runner_budget_checkpoint_and_audit_wiring():
    import ast

    tree = ast.parse(RUNNER_PATH.read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    dictionaries = [node for node in ast.walk(main) if isinstance(node, ast.Dict)]
    checkpoint = next(node for node in dictionaries if any(
        isinstance(key, ast.Constant) and key.value == "pilot_updates" for key in node.keys
    ))
    values = {
        key.value: value for key, value in zip(checkpoint.keys, checkpoint.values)
        if isinstance(key, ast.Constant)
    }
    assert ast.literal_eval(values["pilot_updates"]) == 64
    assert "optimizer" not in values
    assert "training_amendment_sha256" in values
    execution = next(node for node in dictionaries if any(
        isinstance(key, ast.Constant) and key.value == "runner_sha256" for key in node.keys
    ))
    keys = {key.value for key in execution.keys if isinstance(key, ast.Constant)}
    assert {"contract_audit", "config_sha256", "pack_sha256", "memory_fraction"} <= keys
    calls = [node for node in ast.walk(main) if isinstance(node, ast.Call)]
    assert any(isinstance(node.func, ast.Attribute)
               and node.func.attr == "set_per_process_memory_fraction"
               and isinstance(node.args[0], ast.Subscript) for node in calls)
    loops = [node for node in ast.walk(main) if isinstance(node, ast.For)]
    updates = next(node for node in loops if isinstance(node.target, ast.Name) and node.target.id == "update")
    assert ast.literal_eval(updates.iter.args[1]) == 65
    function_names = [
        node.value.func.id if isinstance(node.value.func, ast.Name) else node.value.func.attr
        for node in updates.body if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, (ast.Name, ast.Attribute))
    ]
    assert function_names.index("synchronized_gradient_fingerprint") < function_names.index("audited_step")


@pytest.mark.parametrize("task_id", [None, 0, 2, 3, 5, 6, 12])
def test_fullscale_tasks_all_missing_including_legal_2_3(task_id):
    sample = Sample(Stage(Semantics(task_id)))
    repaired = runner.source_task_sample(sample, {"source": "fullscale_train"})
    assert repaired.stage2.semantics.task_id is None
    assert sample.stage2.semantics.task_id == task_id
    assert repaired.question == sample.question and repaired.answer == sample.answer


@pytest.mark.parametrize("task_id", [None, 0, 2, 3, 5])
def test_formal_source_compatible_tasks_preserved(task_id):
    sample = Sample(Stage(Semantics(task_id)))
    assert runner.source_task_sample(sample, {"source": "formal_train"}) is sample


@pytest.mark.parametrize("record", [{}, {"source": "new"}, {"source": "development"}, {"source": None}])
def test_unknown_or_missing_source_rejected(record):
    with pytest.raises(ValueError, match="source"):
        runner.source_task_sample(Sample(Stage(Semantics(2))), record)


@pytest.fixture
def amendment(tmp_path):
    path = tmp_path / "amendment.json"
    value = {
        "status": "REPLAY_PROTECTED_OBJECTIVE_AMENDMENT_PREREGISTERED",
        "training_objective": "sample_balanced_language_loss_only",
        "formal_parent_and_pack_unchanged": True, "optimizer_updates_before_amendment": 0,
        "additional_training_exposures_authorized": 0, "budget_changes": False,
        "acceptance_changes": False, "development_cohort_changes": False,
        "config_sha256": "registered", "task_id_policy": runner.AMENDED_TASK_ID_POLICY,
        "auxiliary_weight": 0.0, "applies_to_both_arms": True,
    }
    runner.write_json(path, value)
    return path, value


def test_training_amendment_identity(amendment):
    path, value = amendment
    checksum = runner.digest(path)
    result = runner.training_amendment_identity(path, checksum, "registered")
    assert result["path"] == str(path.resolve()) and result["sha256"] == checksum
    assert all(result[key] == value[key] for key in (
        "config_sha256", "task_id_policy", "auxiliary_weight", "applies_to_both_arms"
    ))
    with pytest.raises(ValueError, match="identity"):
        runner.training_amendment_identity(path, "other_hash", "registered")


@pytest.mark.parametrize("key,value", [
    ("config_sha256", "other_registration"), ("auxiliary_weight", 0.1),
    ("auxiliary_weight", False), ("task_id_policy", runner.TASK_ID_POLICY),
    ("applies_to_both_arms", False),
])
def test_training_amendment_binding_or_objective_drift(amendment, key, value):
    path, document = amendment
    document[key] = value
    runner.write_json(path, document)
    with pytest.raises(ValueError, match="binding or objective"):
        runner.training_amendment_identity(path, runner.digest(path), "registered")


@pytest.mark.parametrize("path,checksum", [(None, None), (Path("unused"), None), (None, "sha")])
def test_training_amendment_required(path, checksum):
    with pytest.raises(ValueError, match="sealed training amendment"):
        runner.training_amendment_identity(path, checksum, "registered")


@pytest.fixture
def identity_pack_and_selection(config):
    original = [
        SimpleNamespace(stage2=SimpleNamespace(
            sample_id=f"old_{index}", pair_id=f"old_pair_{index}", semantics=Semantics(2)
        )) for index in range(4096)
    ]
    new = [
        SimpleNamespace(stage2=SimpleNamespace(
            sample_id=f"new_{index}", pair_id=f"new_pair_{index}", semantics=Semantics(3)
        )) for index in range(4096)
    ]
    pack = {
        runner.ARMS[0]: [sample for pair in zip(original, original) for sample in pair],
        runner.ARMS[1]: [sample for pair in zip(original, new) for sample in pair],
    }
    selection = {"partition": "train", "seed": config["seed"], "arms": {
        arm: [{"sample_id": sample.stage2.sample_id, "visual_group_id": sample.stage2.pair_id,
               "task_id": sample.stage2.semantics.task_id,
               "source": "fullscale_train" if arm == runner.ARMS[1] and index % 2 else "formal_train"}
              for index, sample in enumerate(samples)] for arm, samples in pack.items()
    }}
    return pack, selection


def test_selection_full_identity_and_interleave(config, identity_pack_and_selection):
    pack, selection = identity_pack_and_selection
    runner.validate_selection(pack, selection, config)
    assert sum(record["source"] == "fullscale_train"
               for record in selection["arms"][runner.ARMS[1]]) == 4096


@pytest.mark.parametrize("key,value", [
    ("sample_id", "other_sample"), ("visual_group_id", "other_pair"), ("task_id", 2),
    ("source", "new"), ("source", None), ("source", "formal_train"),
])
def test_selection_identity_and_source_drift(config, identity_pack_and_selection, key, value):
    pack, selection = identity_pack_and_selection
    selection["arms"][runner.ARMS[1]][1][key] = value
    with pytest.raises(ValueError):
        runner.validate_selection(pack, selection, config)


def test_selection_missing_source_and_count_rejected(config, identity_pack_and_selection):
    pack, selection = identity_pack_and_selection
    del selection["arms"][runner.ARMS[1]][1]["source"]
    with pytest.raises(ValueError, match="source"):
        runner.validate_selection(pack, selection, config)
    selection["arms"][runner.ARMS[1]].pop()
    with pytest.raises(ValueError, match="count"):
        runner.validate_selection(pack, selection, config)


def test_selection_common_old_stream_drift(config, identity_pack_and_selection):
    pack, selection = identity_pack_and_selection
    selection["arms"][runner.ARMS[1]][0]["extra"] = "changed"
    with pytest.raises(ValueError, match="common original"):
        runner.validate_selection(pack, selection, config)


def test_run_requires_training_amendment_before_cuda(config, tmp_path, monkeypatch):
    import torch

    path = tmp_path / "config.json"
    runner.write_json(path, config)
    audit = tmp_path / "audit.json"
    runner.write_json(audit, {"passed": True, "config_sha256": runner.digest(path)})
    monkeypatch.setattr("sys.argv", ["runner", "--config", str(path), "--config-sha256",
                                     runner.digest(path), "--mode", "run", "--contract-audit",
                                     str(audit), "--contract-audit-sha256", runner.digest(audit)])

    def forbidden(*args, **kwargs):
        pytest.fail("Run without objective amendment must not touch CUDA")

    monkeypatch.setattr(torch.cuda, "set_device", forbidden)
    with pytest.raises(ValueError, match="sealed training amendment"):
        runner.main()


def test_contract_audit_binds_both_science_and_amendment(tmp_path):
    path = tmp_path / "audit.json"
    runner.write_json(path, {"passed": True, "config_sha256": "science",
                             "training_amendment_sha256": "amendment"})
    runner.contract_audit_identity(path, runner.digest(path), "science", "amendment")
    with pytest.raises(ValueError, match="amendment binding"):
        runner.contract_audit_identity(path, runner.digest(path), "science", "wrong")
    runner.write_json(path, {"passed": True, "config_sha256": "science"})
    with pytest.raises(ValueError, match="amendment binding"):
        runner.contract_audit_identity(path, runner.digest(path), "science", "amendment")


@pytest.mark.parametrize("key,value", [
    ("status", "unregistered"), ("training_objective", "language_and_auxiliary"),
    ("formal_parent_and_pack_unchanged", False), ("optimizer_updates_before_amendment", 1),
    ("additional_training_exposures_authorized", 1), ("budget_changes", True),
    ("acceptance_changes", True), ("development_cohort_changes", True),
])
def test_amendment_unchanged_budget_and_objective_fields(amendment, key, value):
    path, document = amendment
    document[key] = value
    runner.write_json(path, document)
    with pytest.raises(ValueError, match="objective policy drift"):
        runner.training_amendment_identity(path, runner.digest(path), "registered")


def test_actual_registered_amendment_and_contract_schema():
    config_path = runner.ROOT / "configs/development/agrimoe_replay_protected_pilot_20261012_v1.json"
    amendment_path = runner.ROOT / "configs/development/agrimoe_replay_protected_objective_amendment_20261012_v1.json"
    runner.training_amendment_identity(amendment_path, runner.digest(amendment_path), runner.digest(config_path))


def test_validate_can_verify_amendment_without_contract_audit(config, tmp_path, monkeypatch, amendment, capsys):
    path = tmp_path / "config.json"
    runner.write_json(path, config)
    amendment_path, document = amendment
    document["config_sha256"] = runner.digest(path)
    runner.write_json(amendment_path, document)
    monkeypatch.setattr("sys.argv", ["runner", "--config", str(path), "--config-sha256",
                                     runner.digest(path), "--training-amendment", str(amendment_path),
                                     "--training-amendment-sha256", runner.digest(amendment_path)])
    monkeypatch.setattr(runner, "checked", lambda spec: tmp_path)
    runner.main()
    output = json.loads(capsys.readouterr().out)
    assert output["training_amendment"]["sha256"] == runner.digest(amendment_path)
    assert output["contract_audit"] is None

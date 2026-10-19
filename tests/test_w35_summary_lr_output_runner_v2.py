"""Independent runner regression checks; no CUDA, registrations or output runs."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts import evaluate_w35_summary_lr_outputs_v2 as runner


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--mode", "report"],
        ["--config", "absent", "--sha256", "a" * 64, "--mode", "gpu"],
        [
            "--config",
            "absent",
            "--sha256",
            "a" * 64,
            "--mode",
            "cpu",
            "--cpu-audit-sha256",
            "b" * 64,
        ],
        ["--print-registration-template", "--mode", "cpu"],
    ],
)
def test_cli_rejects_before_artifact_reads(argv, monkeypatch):
    monkeypatch.setattr(runner, "load_registration", lambda *a: pytest.fail("artifact access"))
    with pytest.raises(SystemExit):
        runner.main(argv)


def test_template_is_read_only_and_independent(monkeypatch, capsys):
    monkeypatch.setattr(runner, "write_json", lambda *a: pytest.fail("template wrote output"))
    runner.main(["--print-registration-template"])
    config = json.loads(capsys.readouterr().out)
    assert config["status"] == "W35_SUMMARY_LR_OUTPUTS_REGISTERED"
    assert "artifact_config_sha256" not in config
    assert "cpu_audit_sha256" not in config
    assert config["sample_request_budget"] == len(config["cases"]) * 332
    assert config["output_review_policy"]["ce_eligibility"] == "each_arm_audited_ce_best_only"
    assert 1 <= len(config["cases"]) <= 3
    assert {e["path"] for e in config["implementation"]} == {
        str(runner.ROOT / p) for p in runner.IMPLEMENTATION
    }
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("mode,visible", [("cpu", "0"), ("gpu", ""), ("gpu", "2"), ("report", "")])
def test_visibility_rejected_before_reads(mode, visible, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    with pytest.raises((ValueError, PermissionError)):
        runner.load_registration(Path("/absent"), "f" * 64, mode)


def test_manifest_checks_every_hash_and_duplicates(tmp_path):
    paths = [tmp_path / f"artifact{i}" for i in range(3)]
    for p in paths:
        p.write_text(p.name)
    manifest = {"schema_version": 1, "artifacts": [runner.binding(p) for p in paths]}
    assert len(runner.verify_input_manifest(manifest)) == 3
    duplicate = {**manifest, "artifacts": manifest["artifacts"] * 2}
    with pytest.raises(ValueError, match="Duplicate"):
        runner.verify_input_manifest(duplicate)
    paths[-1].write_text("changed final entry")
    with pytest.raises(ValueError):
        runner.verify_input_manifest(manifest)


def test_live_training_pid_prevents_terminal_reads(monkeypatch):
    config = runner.registration_template()
    original = runner.source.read_bound
    virtual = Path("/in-memory-unregistered-output-proposal")
    reads = []

    def read(entry):
        reads.append(entry["path"])
        return config if entry["path"] == str(virtual) else original(entry)

    monkeypatch.setattr(runner.source, "read_bound", read)
    monkeypatch.setattr(
        runner.terminal,
        "wait_for_exit",
        lambda *a: (_ for _ in ()).throw(RuntimeError("training active")),
    )
    with pytest.raises(RuntimeError, match="training active"):
        runner.load_registration(virtual, "f" * 64, "cpu")
    assert reads == [str(virtual), config["gpu_launch"]["path"]]


def model_fixture(count=393):
    model = torch.nn.Module()
    for index in range(count):
        model.register_parameter(
            f"role_{index}",
            torch.nn.Parameter(torch.tensor([1.125], dtype=torch.bfloat16), requires_grad=False),
        )
    model.register_parameter(
        "outside",
        torch.nn.Parameter(torch.tensor([2.5], dtype=torch.bfloat16), requires_grad=False),
    )
    model.register_buffer("persistent", torch.tensor([4.0]))
    model.moe_controller = SimpleNamespace(
        router_locked=True, layers=[SimpleNamespace(router=SimpleNamespace(active_noise=0.0))]
    )
    return model.eval()


def test_only_393_roles_promoted_before_exact_unrounded_copy():
    model = model_fixture()
    ids = {n: id(p) for n, p in model.named_parameters()}
    state = {n: torch.tensor([1.1234567]) for n, _ in model.named_parameters() if n != "outside"}
    assert float(state["role_0"][0]) != float(state["role_0"].bfloat16()[0])
    runner.initialize_fp32_roles(
        model, state, torch, lambda n: "lora" if n.startswith("role_") else "frozen"
    )
    runner.assert_state_exact(model, state)
    assert model.outside.dtype == torch.bfloat16
    assert {n: id(p) for n, p in model.named_parameters()} == ids
    assert all(not p.requires_grad for p in model.parameters())


def test_incomplete_role_roster_fails_before_precision_mutation():
    model = model_fixture(392)
    with pytest.raises(ValueError, match="roster"):
        runner.initialize_fp32_roles(model, {}, torch, lambda n: "lora")
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())


@pytest.mark.parametrize("mutation", ["value", "object", "buffer", "controller", "noise"])
def test_role_guard_catches_value_identity_buffer_and_plain_controller(mutation):
    model = model_fixture(1)
    before = runner.role.value_guard(model, torch)
    if mutation == "value":
        model.outside.data.add_(1)
    elif mutation == "object":
        model.outside = torch.nn.Parameter(model.outside.detach().clone(), requires_grad=False)
    elif mutation == "buffer":
        model.persistent.add_(1)
    elif mutation == "controller":
        model.moe_controller.router_locked = False
    else:
        model.moe_controller.layers[0].router.active_noise = 0.1
    with pytest.raises(RuntimeError):
        runner.role.assert_value_guard(model, before, torch)


def test_switch_rejects_outside_value_change_even_without_version_increment(monkeypatch):
    model = model_fixture(1)
    model.role_0.data = model.role_0.data.float()
    original = runner.copy_state_exact

    def bad_copy(model, state):
        original(model, state)
        model.outside.data.add_(1)

    monkeypatch.setattr(runner, "copy_state_exact", bad_copy)
    with pytest.raises(RuntimeError, match="outside"):
        runner.switch_state(model, {"role_0": torch.tensor([1.01])}, torch)


def test_request_resource_wrapper_preserves_score_context_and_return(monkeypatch):
    events = []
    score_context = object()
    result = ({"prediction": "a"}, {"candidate_score_calls": 1, "generation_calls": 0})
    config = {"contract": "GPU2"}

    def resource(c, *, starting):
        assert c is config and starting is False
        events.append("resource")

    def predict(*args, **kwargs):
        assert args == ("model", "batch", "plan")
        assert kwargs["score_context"] is score_context
        events.append("predict")
        return result

    monkeypatch.setattr(runner.training_runner, "ensure_gpu", resource)
    adapter = runner.ResourceCheckedVisual(SimpleNamespace(predict_aligned_native=predict), config)
    for _ in range(332):
        assert (
            adapter.predict_aligned_native("model", "batch", "plan", score_context=score_context)
            is result
        )
    assert events == ["resource", "predict"] * 332
    monkeypatch.setattr(
        runner.training_runner,
        "ensure_gpu",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("resource lost")),
    )
    with pytest.raises(RuntimeError, match="resource lost"):
        adapter.predict_aligned_native("model", "batch", "plan", score_context=score_context)
    assert events[-1] == "predict"


@pytest.fixture
def raw_fixture(tmp_path):
    plans = [
        {"sample_id": str(i), "question": "public", "candidates": {"aligned_native": []}}
        for i in range(332)
    ]
    rows = [
        {
            "sample_id": str(i),
            "prediction": "output",
            "candidates": [],
            "candidate_scores": None,
            "decoder_variant": "aligned_native",
        }
        for i in range(332)
    ]
    cases = [{"name": "parent"}] + [{"name": f"case{i}"} for i in range(2)]
    reg = SimpleNamespace(cases=cases, digest="f" * 64)
    prepared = {
        "plans": plans,
        "records": [{"sample": SimpleNamespace(answer="reference")} for _ in range(332)],
    }
    raw = {case["name"]: copy.deepcopy(rows) for case in cases}
    (tmp_path / "gpu").mkdir()
    for name, values in raw.items():
        (tmp_path / "gpu" / f"{name}_raw.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in values)
        )
    return reg, prepared, raw


def test_all_registered_cases_saved_and_hashed_before_reference_attachment(raw_fixture, tmp_path, monkeypatch):
    reg, prepared, raw = raw_fixture
    attach = runner.shared.attach_references

    def observe(values, cases, prepared):
        barrier = json.loads((tmp_path / "public_output_barrier.json").read_text())
        assert len(barrier["artifacts_sha256"]) == len(reg.cases)
        for path, digest in barrier["artifacts_sha256"].items():
            assert runner.sha256(tmp_path / path) == digest
        return attach(values, cases, prepared)

    monkeypatch.setattr(runner.shared, "attach_references", observe)
    scored = runner.output_barrier(tmp_path, raw, reg, prepared)
    assert len(scored) == len(reg.cases)
    assert all(len(values) == 332 for values in scored.values())
    assert scored["parent"][0]["reference"] == "reference"
    assert "reference" not in raw["parent"][0]


@pytest.mark.parametrize(
    "fault", ["missing_case", "prefix", "reference", "order", "disk", "newline"]
)
def test_barrier_rejects_incomplete_or_contaminated_outputs(
    fault, raw_fixture, tmp_path, monkeypatch
):
    reg, prepared, raw = raw_fixture
    path = tmp_path / "gpu" / "case1_raw.jsonl"
    if fault == "missing_case":
        del raw["case1"]
    elif fault == "prefix":
        raw["case1"].pop()
    elif fault == "reference":
        raw["case1"][0]["reference"] = "secret"
    elif fault == "order":
        raw["case1"].reverse()
    elif fault == "disk":
        path.write_text(path.read_text().replace('"output"', '"changed"', 1))
    else:
        path.write_text(path.read_text().rstrip("\n"))
    monkeypatch.setattr(
        runner.shared, "attach_references", lambda *a: pytest.fail("early references")
    )
    with pytest.raises(ValueError):
        runner.output_barrier(tmp_path, raw, reg, prepared)


def test_gpu_requires_bound_cpu_audit_and_fresh_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    reg = SimpleNamespace(config={"output": "out"})
    prepared = {"cpu": {"config_sha256": "new-sha", "boundary": {"batches_checked": 332}}}
    out = tmp_path / "out"
    out.mkdir()
    runner.write_json(out / "cpu_audit.json", prepared["cpu"])
    digest = runner.sha256(out / "cpu_audit.json")
    runner.verify_cpu(reg, prepared, digest)
    with pytest.raises(ValueError):
        runner.verify_cpu(reg, prepared, None)
    with pytest.raises(ValueError):
        runner.verify_cpu(reg, {"cpu": {"config_sha256": "old-sha"}}, digest)
    (out / "gpu").mkdir()
    with pytest.raises(FileExistsError):
        runner.verify_cpu(reg, prepared, digest)


def test_report_uses_only_canonical_analysis_primary():
    analysis = {
        "cases": {
            "parent": {
                "primary": {
                    "micro": 0.123456,
                    "macro_dataset_task": 0.25,
                    "macro_answer_mode": 0.5,
                    "answer_mode": {"generation": 0.375, "short": 0.625},
                },
                "ce_selected_eligible": False,
                "screen": {"output_screen_pass": False},
            }
        },
        "candidates_for_development_registration": [],
    }
    report = runner.render_report(
        analysis, {"generation_calls": 1912, "candidate_score_calls": 744}
    )
    assert "0.123456" in report and "each_arm_audited_ce_best_only" in report
    assert "0.375" in report and "0.625" in report and "22" in report
    assert "Output screen" in report and "task-correct" in report
    assert "1912" in report and "744" in report and "底层 forwards 未计量" in report


def test_real_cpu_pack_all_snapshots_and_332_stage2_boundaries(monkeypatch):
    """Read existing Train artifacts only; execute preflight entirely in memory."""
    config = runner.registration_template()
    virtual = Path("/in-memory-unregistered-output-proposal")
    original = runner.source.read_bound

    def read(entry):
        return copy.deepcopy(config) if entry["path"] == str(virtual) else original(entry)

    monkeypatch.setattr(runner.source, "read_bound", read)
    reg = runner.load_registration(virtual, "f" * 64, "cpu")
    runner.install_registered_bridge(runner.checked(config["runtime_snapshot"]))
    from scripts import train_uft_r2s_w29_unified_batch1 as w29

    prepared = runner.prepare(reg, torch, w29)
    cpu = prepared["cpu"]
    assert cpu["config_sha256"] == "f" * 64
    assert cpu["boundary"]["batches_checked"] == 332
    assert cpu["boundary"]["collator"] == "agrimoe.data.stage2.Stage2Collator"
    assert cpu["model_forwards"] == 0 and not torch.cuda.is_initialized()
    assert len(prepared["states"]) == len(reg.cases) - 1
    assert {arm: len(values) for arm, values in cpu["delta_audits"].items()} == {
        arm: len(reg.training["arms"][arm]["snapshots"]) for arm in runner.experiment.ARMS
    }
    assert all(
        a["tensor_count"] == 393 and a["parameter_count"] == 7217071
        for values in cpu["delta_audits"].values()
        for a in values.values()
    )
    for arm in runner.experiment.ARMS:
        best = reg.training["arms"][arm]["best_step"]
        expected = "parent" if best == 0 else f"{arm}_exposure_{best * 4:04d}"
        assert reg.aliases[f"{arm}:ce_best"] == expected
    # Topology alone cannot authenticate the tensor digest; actual replay must reject a fake one.
    proposal = copy.deepcopy(reg.proposal)
    if len(proposal["cases"]) == 1:
        pytest.skip("Both CE bests are the parent; no delta case exists")
    proposal["cases"][1]["weight_identity"] = "f" * 64
    runner.contract.validate_cases(proposal, reg.audit, reg.training)
    from dataclasses import replace

    with pytest.raises(ValueError, match="identity/alias"):
        runner.replay_deltas(replace(reg, proposal=proposal), prepared["parent"], torch, w29)


def test_gpu_main_keeps_visibility_fixed_without_initializing_cuda(monkeypatch):
    from contextlib import nullcontext

    import scripts

    config = {"gpu_uuid": runner.FIXED["gpu_uuid"], "runtime_snapshot": {}}
    reg = SimpleNamespace(config=config)
    visible = config["gpu_uuid"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    monkeypatch.setattr(runner, "load_registration", lambda *args: reg)
    monkeypatch.setattr(runner, "stage_lock", lambda *args: nullcontext())
    monkeypatch.setattr(runner, "checked", lambda value: value)
    monkeypatch.setattr(runner, "install_registered_bridge", lambda *args: None)
    for name in (
        "train_uft_r2s_w29_unified_batch1",
        "evaluate_uft_r2s_w24_development_answer_modes",
        "evaluate_uft_r2s_w35_answer_mode_development",
        "w35_visual_dependence",
    ):
        monkeypatch.setattr(scripts, name, SimpleNamespace(), raising=False)
    events = []

    def prepare(reg, torch, w29):
        assert runner.os.environ["CUDA_VISIBLE_DEVICES"] == visible
        assert not torch.cuda.is_initialized()
        events.append("cpu_prepare")
        return {}

    def gpu(*args):
        assert runner.os.environ["CUDA_VISIBLE_DEVICES"] == visible
        events.append("gpu_dispatch")

    monkeypatch.setattr(runner, "prepare", prepare)
    monkeypatch.setattr(runner, "run_gpu", gpu)
    runner.main(
        [
            "--config",
            "/in-memory",
            "--sha256",
            "f" * 64,
            "--mode",
            "gpu",
            "--cpu-audit-sha256",
            "a" * 64,
        ]
    )
    assert events == ["cpu_prepare", "gpu_dispatch"]
    assert runner.os.environ["CUDA_VISIBLE_DEVICES"] == visible
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize(
    "field,value",
    [
        ("sample_request_budget", 0),
        ("unexpected_override", True),
        ("allowed_cotenant_suite", {}),
        ("implementation", []),
    ],
)
def test_registration_rejects_scope_or_binding_overrides(field, value, monkeypatch):
    config = runner.registration_template()
    config[field] = value
    virtual = Path("/in-memory-unregistered-output-proposal")
    original = runner.source.read_bound

    def read(entry):
        return config if entry["path"] == str(virtual) else original(entry)

    monkeypatch.setattr(runner.source, "read_bound", read)
    monkeypatch.setattr(
        runner.source,
        "load_registration",
        lambda *a: pytest.fail("invalid registration reached public loading"),
    )
    with pytest.raises(ValueError):
        runner.load_registration(virtual, "f" * 64, "cpu")

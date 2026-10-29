from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts import compare_agrimoe_short_decode_v1 as runner
from scripts.train_agrimoe_mean_residual_v1 import Requests

CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs/development/agrimoe_short_decode_20261028_v1.json"
)
UUID = "GPU-00000000-0000-0000-0000-000000000000"


def config():
    return json.loads(CONFIG.read_text())


def ready_config():
    value = config()
    value.update(
        execution_enabled=True,
        approved_by_user=True,
        authorization_reference="synthetic only",
        source_tree_sha256="a" * 64,
    )
    value["resource"].update(gpu_uuid=UUID, seconds=300)
    return value


def test_closed_registration_has_zero_training_and_exact_workload():
    value = config()
    value.update(execution_enabled=False, approved_by_user=False)
    runner.validate(value)
    with pytest.raises(ValueError, match="not authorized"):
        runner.validate(value, True)
    assert value["budget"]["generation_requests"] == 2 * 2 * 2283
    assert value["budget"]["generation_lm_forwards_max"] == 2 * 2 * 2283 * 96
    assert value["budget"]["optimizer_updates"] == value["budget"]["backward_calls"] == 0
    runner.validate(ready_config(), True)


@pytest.mark.parametrize(
    "mutation",
    ["tokens", "sampling", "scope", "updates", "seeds", "order", "boolean_minimum", "output"],
)
def test_single_factor_registration_rejects_changes(mutation):
    value = config()
    if mutation == "tokens":
        value["generation"]["max_new_tokens"] = 32
    elif mutation == "sampling":
        value["generation"]["do_sample"] = True
    elif mutation == "scope":
        value["scope"]["partition"] = "test"
    elif mutation == "updates":
        value["budget"]["optimizer_updates"] = 1
    elif mutation == "seeds":
        value["runs"] = value["runs"][:1]
    elif mutation == "order":
        value["min_new_tokens"] = [1, 2]
    elif mutation == "boolean_minimum":
        value["min_new_tokens"] = [2, True]
    else:
        value["output_dir"] = "../elsewhere"
    with pytest.raises(ValueError):
        runner.validate(value)


@pytest.mark.parametrize("minimum,after_one", [(1, False), (2, True)])
def test_real_transformers_eos_processor_after_one_label_token(minimum, after_one):
    from transformers.generation.logits_process import MinNewTokensLengthLogitsProcessor

    process = MinNewTokensLengthLogitsProcessor(3, minimum, 7, device="cpu")
    actual = process(torch.ones((1, 4), dtype=torch.long), torch.zeros((1, 10)))
    assert bool(torch.isneginf(actual[0, 7])) is after_one
    assert not bool(
        torch.isneginf(process(torch.ones((1, 5), dtype=torch.long), torch.zeros((1, 10)))[0, 7])
    )


class Stage(nn.Module):
    def forward(self, batch):
        return batch.task_ids


class Language(nn.Module):
    def forward(self, input_ids, **kwargs):
        return input_ids


class Model(nn.Module):
    _suppress_visual_prefix = False

    def __init__(self, mutation=None):
        super().__init__()
        self.stage2_model = Stage()
        self.language_model = Language()
        self.weight = nn.Parameter(torch.ones(1))
        self.calls = []
        self.mutation = mutation

    def generate(self, batch, max_new_tokens, min_new_tokens):
        assert not torch.is_grad_enabled()
        self.calls.append((max_new_tokens, min_new_tokens))
        self.stage2_model(batch.stage2)
        for _ in range(min_new_tokens + 1):
            self.language_model(input_ids=torch.ones((1, 1), dtype=torch.long), use_cache=True)
        if self.mutation == "weight":
            self.weight.add_(1)
        if self.mutation == "mode":
            self.train()
        if self.mutation == "gradient":
            self.weight.requires_grad_(True)
        return ["yes extra" if min_new_tokens == 2 else "yes"]


def fixtures():
    samples = [SimpleNamespace(stage2=SimpleNamespace(sample_id=f"s{i}")) for i in range(2)]
    expected = [{"sample_id": s.stage2.sample_id, "prediction": "yes extra"} for s in samples]

    def make_batch(sample):
        return SimpleNamespace(
            answers=("__INFERENCE_ONLY__",),
            questions=("Is this visible?",),
            stage2=SimpleNamespace(task_ids=torch.ones(1, dtype=torch.long)),
        )

    return samples, expected, make_batch


def test_actual_generation_hooks_pairing_frozen_state_and_progress():
    samples, expected, batch = fixtures()
    model = Model()
    progress = []
    with Requests(model) as requests:
        raw, selection, bank = runner.collect_pair(
            model,
            samples,
            batch,
            lambda m: None,
            expected,
            requests,
            20261053,
            device="cpu",
            controls=lambda m: {"training": m.training},
            on_progress=lambda minimum, completed: progress.append((minimum, completed)),
        )
    assert model.calls == [(96, 2), (96, 2), (96, 1), (96, 1)]
    assert bank["before"] == bank["after"]
    assert bank["controls_before"] == bank["controls_after"] == {"training": False}
    assert progress == [(2, 0), (2, 2), (1, 0), (1, 2)]
    assert raw["seed20261053_min2"] == expected
    assert [r["prediction"] for r in raw["seed20261053_min1"]] == ["yes", "yes"]
    assert len(selection) == 2 and all(runner.sha(r["prompt_sha256"]) for r in selection)
    budget = runner.trace_budget(requests.records, seeds=(20261053,), count=2)
    assert budget == {
        "generation_requests": 4,
        "stage2_forwards": 4,
        "generation_lm_forwards": 10,
        "optimizer_updates": 0,
        "backward_calls": 0,
    }
    assert not any(p.requires_grad or p.grad is not None for p in model.parameters())


@pytest.mark.parametrize(
    "mutation,match",
    [("weight", "Frozen model"), ("mode", "Model mode"), ("gradient", "gradients")],
)
def test_generation_side_effects_rejected(mutation, match):
    samples, expected, batch = fixtures()
    model = Model(mutation)
    with Requests(model) as requests, pytest.raises(ValueError, match=match):
        runner.collect_pair(
            model, samples, batch, lambda m: None, expected, requests, 20261053, device="cpu"
        )
    assert all(minimum == 2 for _, minimum in model.calls)


def test_replay_failure_blocks_min1():
    samples, expected, batch = fixtures()
    expected[0]["prediction"] = "different original"
    model = Model()
    with Requests(model) as requests, pytest.raises(ValueError, match="intervention blocked"):
        runner.collect_pair(
            model, samples, batch, lambda m: None, expected, requests, 20261053, device="cpu"
        )
    assert model.calls == [(96, 2), (96, 2)]


@pytest.mark.parametrize("mutation", ["answer", "prompt"])
def test_gold_answer_and_prompt_drift_rejected(mutation):
    samples, expected, batch = fixtures()
    calls = []

    def changed(sample):
        b = batch(sample)
        calls.append(None)
        if mutation == "answer":
            b.answers = ("gold must not condition inference",)
        elif len(calls) > 2:
            b.questions = ("Changed prompt",)
        return b

    model = Model()
    with (
        Requests(model) as requests,
        pytest.raises(ValueError, match="Answer passed|prompt changed"),
    ):
        runner.collect_pair(
            model, samples, changed, lambda m: None, expected, requests, 20261053, device="cpu"
        )
    assert all(minimum == 2 for _, minimum in model.calls)


@pytest.mark.parametrize("mutation", ["kind", "count", "position", "stage2", "lm"])
def test_trace_identity_and_budgets(mutation):
    trace = [
        {
            "kind": "gen",
            "arm": f"seed7_min{m}",
            "condition": "correct",
            "position": 0,
            "stage2": 1,
            "lm": 2,
        }
        for m in (2, 1)
    ]
    if mutation == "count":
        trace.pop()
    else:
        trace[0][mutation] = {"kind": "train", "position": 1, "stage2": 2, "lm": 97}[mutation]
    with pytest.raises(ValueError):
        runner.trace_budget(trace, seeds=(7,), count=1)


@pytest.mark.parametrize("mutation", ["shape", "dtype", "nan", "topology"])
def test_checkpoint_restore_rejects_invalid_values(mutation):
    model = nn.Linear(2, 2)
    bank = {n: v.detach().clone() for n, v in model.state_dict().items()}
    if mutation == "shape":
        bank["weight"] = torch.ones(3, 2)
    elif mutation == "dtype":
        bank["weight"] = bank["weight"].double()
    elif mutation == "nan":
        bank["weight"][0, 0] = float("nan")
    else:
        bank["extra"] = torch.ones(1)
    with pytest.raises(ValueError):
        runner.restore_bank(model, bank)


def test_exact_restore_freezes_all_parameters():
    model = nn.Linear(2, 2)
    bank = {n: torch.ones_like(v) for n, v in model.state_dict().items()}
    runner.restore_bank(model, bank)
    assert all(torch.equal(model.state_dict()[n], v) for n, v in bank.items())
    assert not model.training and not any(p.requires_grad for p in model.parameters())


def test_legacy_path_adaptation_is_scoped_even_on_failure(tmp_path):
    from scripts import agrimoe_formal_residual_v1 as formal
    from scripts import diagnose_agrimoe_update_stability_v1 as legacy

    before = formal.ROOT, legacy.ROOT
    with pytest.raises(RuntimeError):
        with runner.original_asset_paths(tmp_path):
            assert formal.ROOT == legacy.ROOT == tmp_path
            raise RuntimeError("synthetic")
    assert (formal.ROOT, legacy.ROOT) == before


@pytest.mark.parametrize("exceptional_exit", [False, True])
def test_nested_model_asset_resolvers_use_asset_root_and_restore(tmp_path, exceptional_exit):
    from scripts import audit_agrimoe_visual_margin_v1 as audit
    from scripts import tune_agrimoe_regularizer_lifecycle_v1 as source
    from scripts import tune_agrimoe_visual_margin_v1 as visual

    artifact = tmp_path / "outputs" / "parent.pt"
    artifact.parent.mkdir()
    artifact.write_bytes(b"synthetic pinned asset")
    spec = {"path": "outputs/parent.pt", "sha256": runner.digest(artifact)}
    before = source.ROOT, audit.ROOT, runner.ROOT

    def resolve():
        with runner.original_asset_paths(tmp_path):
            assert visual.checked(spec) == audit.checked(spec) == artifact
            assert runner.ROOT == before[2]
            with runner.original_asset_paths(tmp_path / "nested"):
                assert source.ROOT == audit.ROOT == tmp_path / "nested"
            assert source.ROOT == audit.ROOT == tmp_path
            with pytest.raises(ValueError, match="SHA-256 mismatch|SHA256 mismatch"):
                visual.checked({**spec, "sha256": "0" * 64})
            if exceptional_exit:
                raise RuntimeError("synthetic load failure")

    if exceptional_exit:
        with pytest.raises(RuntimeError, match="synthetic load failure"):
            resolve()
    else:
        resolve()
    assert (source.ROOT, audit.ROOT, runner.ROOT) == before


@pytest.mark.parametrize("mutation", [None, "missing_parent", "changed_bank"])
def test_parent_asset_preflight_checks_nested_dependencies_without_model(
    tmp_path, monkeypatch, mutation
):
    from scripts import agrimoe_direct_residual_protocol_v4 as old
    from scripts import run_agrimoe_track_b as training

    def forbidden(*args, **kwargs):
        pytest.fail("CPU asset preflight must not construct a model or deserialize weights")

    monkeypatch.setattr(training, "build_model", forbidden)
    monkeypatch.setattr(torch, "load", forbidden)
    monkeypatch.setattr(old, "validate", lambda *args: None)

    def pin(name, data):
        artifact = tmp_path / name
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(data)
        return {"path": name, "sha256": runner.digest(artifact)}

    source = {
        "inputs": {
            name: pin(f"inputs/{name}", b"synthetic")
            for name in ("parent", "vocabulary", "query_config", "moe_config")
        },
        "qwen": {"path": str(tmp_path / "qwen"), "files": {}},
    }
    shard = pin("qwen/shard", b"synthetic shard")
    source["qwen"]["files"]["shard"] = shard["sha256"]
    parent = {
        "bindings": {
            "source_config": pin("source.json", json.dumps(source).encode()),
            "base_bank": pin("outputs/base.pt", b"synthetic bank"),
        }
    }
    original = {"parent_registration": pin("parent.json", json.dumps(parent).encode())}
    if mutation == "missing_parent":
        (tmp_path / source["inputs"]["parent"]["path"]).unlink()
    elif mutation == "changed_bank":
        (tmp_path / "outputs/base.pt").write_bytes(b"tampered")
    if mutation:
        with pytest.raises((ValueError, FileNotFoundError)):
            runner.verify_parent_assets(original, tmp_path)
    else:
        runner.verify_parent_assets(original, tmp_path)


def test_v2_registration_is_separate_and_rejects_unauthorized_execution():
    value = runner.read(CONFIG.with_name("agrimoe_short_decode_20261029_v2.json"))
    runner.validate(value)
    assert value["experiment_id"] != config()["experiment_id"]
    assert value["output_dir"] != config()["output_dir"]
    if value["approved_by_user"] and value["execution_enabled"]:
        runner.validate(value, True)
    value.update(approved_by_user=False, execution_enabled=False, authorization_reference=None)
    assert value["runs"] == config()["runs"]
    assert value["generation"] == config()["generation"]
    assert value["budget"] == config()["budget"]
    with pytest.raises(ValueError, match="not authorized"):
        runner.validate(value, True)
    value["experiment_id"] += "_unregistered"
    with pytest.raises(ValueError, match="Decode identity"):
        runner.validate(value)


def sealed_fixture(tmp_path):
    value = ready_config()
    path = tmp_path / "config.json"
    runner.write(path, value)
    out = tmp_path / "run"
    out.mkdir()
    (out / "registration.json").write_bytes(path.read_bytes())
    for name in runner.SEALED:
        if name not in ("registration.json", "provenance.json"):
            runner.write(out / name, {})
    runner.write(
        out / "provenance.json",
        {"config_sha256": runner.digest(path), "source_tree_sha256": value["source_tree_sha256"]},
    )
    runner.write(
        out / "measurement_seal.json",
        {
            "sealed_before_scoring": True,
            "artifacts": {n: runner.digest(out / n) for n in runner.SEALED},
        },
    )
    receipt = {
        "launcher_succeeded": True,
        "exit_code": 0,
        "elapsed_seconds": 1,
        "config_sha256": runner.digest(path),
        "measurement_seal_sha256": runner.digest(out / "measurement_seal.json"),
        "provenance_sha256": runner.digest(out / "provenance.json"),
    }
    runner.write(out / "completion_receipt.json", receipt)
    return value, path, out


@pytest.mark.parametrize("mutation", ["raw", "reseal", "failed", "exit", "elapsed", "missing"])
def test_seal_receipt_barrier(tmp_path, mutation):
    value, path, out = sealed_fixture(tmp_path)
    runner.verify_measurement(value, path, out)
    if mutation in ("raw", "reseal"):
        (out / "private_predictions.json").write_text("{} changed")
        if mutation == "reseal":
            seal = runner.read(out / "measurement_seal.json")
            seal["artifacts"]["private_predictions.json"] = runner.digest(
                out / "private_predictions.json"
            )
            (out / "measurement_seal.json").write_text(json.dumps(seal))
    elif mutation == "failed":
        runner.write(out / "failure.json", {})
    elif mutation == "missing":
        (out / "completion_receipt.json").unlink()
    else:
        receipt = runner.read(out / "completion_receipt.json")
        receipt["exit_code" if mutation == "exit" else "elapsed_seconds"] = (
            1 if mutation == "exit" else 301
        )
        (out / "completion_receipt.json").write_text(json.dumps(receipt))
    with pytest.raises((ValueError, FileNotFoundError)):
        runner.verify_measurement(value, path, out)


def test_format_diagnostic_is_not_a_relaxed_scorer():
    rows = [
        {
            "dataset": "plantexpertvqa",
            "answer_mode": "short",
            "reference": "Yes",
            "prediction": "Yes extra",
        },
        {
            "dataset": "plantexpertvqa",
            "answer_mode": "short",
            "reference": "No",
            "prediction": "No",
        },
        {"dataset": "cddm", "answer_mode": "generation", "reference": "x", "prediction": ""},
    ]
    assert runner.format_diagnostics(rows) == {
        "binary_reference_n": 2,
        "binary_exact": 1,
        "binary_correct_first_word_with_extra_tokens": 1,
        "empty_normalized_prediction": 1,
    }


@pytest.mark.parametrize("mode", ["success", "exit", "timeout", "missing_seal", "spawn_error"])
def test_launcher_retains_failure_and_receipt_without_gpu(tmp_path, monkeypatch, mode):
    value = ready_config()
    path = tmp_path / "config.json"
    runner.write(path, value)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    from scripts import diagnose_agrimoe_prefix_ablation_v1 as prefix
    from scripts import diagnose_agrimoe_update_stability_v1 as legacy
    from scripts import tune_agrimoe_regularizer_lifecycle_v1 as resource

    monkeypatch.setattr(prefix, "_clean_git", lambda *a: None)
    monkeypatch.setattr(legacy, "tree_digest", lambda: value["source_tree_sha256"])
    monkeypatch.setattr(resource, "check_gpu_resource", lambda *a: None)
    monkeypatch.setattr(
        runner,
        "controller_binding",
        lambda *a: {"controller_commit": "d" * 40, "controller_plan_sha256": "e" * 64},
    )
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **kw: "f" * 40)
    monkeypatch.setattr(runner.os, "killpg", lambda *a: None)
    out = tmp_path / value["output_dir"]

    class Process:
        pid = 999999
        returncode = None

        def __init__(self, *a, **kw):
            assert kw["env"]["CUDA_VISIBLE_DEVICES"] == UUID
            assert not (out / "completion_receipt.json").exists()
            if mode == "spawn_error":
                raise OSError("synthetic")
            if mode == "success":
                runner.write(out / "measurement_seal.json", {"synthetic": True})

        def wait(self, timeout=None):
            if mode == "timeout" and timeout is not None:
                raise runner.subprocess.TimeoutExpired("synthetic", timeout)
            self.returncode = 1 if mode == "exit" else 0
            return self.returncode

        def poll(self):
            return self.returncode

    monkeypatch.setattr(runner.subprocess, "Popen", Process)
    if mode == "success":
        runner.launch(value, path, tmp_path, UUID)
    else:
        with pytest.raises((OSError, ValueError, runner.subprocess.TimeoutExpired)):
            runner.launch(value, path, tmp_path, UUID)
    assert runner.read(out / "completion_receipt.json")["launcher_succeeded"] is (mode == "success")
    assert (out / "failure.json").exists() is (mode != "success")
    with pytest.raises(ValueError, match="No overwrite"):
        runner.launch(value, path, tmp_path, UUID)


def test_cpu_audit_scores_only_sealed_paired_outputs(tmp_path, monkeypatch):
    from agrimoe.data import AgriculturalSemantics, Stage2Sample, VisionLanguageSample
    from scripts.agrimoe_development_repair import sanitize_sample
    from scripts.agrimoe_formal_residual_v1 import reference_rows

    value, path, out = sealed_fixture(tmp_path)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    # validate() expects its registered path; move the entirely synthetic fixture there.
    target = tmp_path / value["output_dir"]
    target.parent.mkdir(parents=True)
    out.rename(target)
    out = target
    samples = [
        VisionLanguageSample(
            Stage2Sample(
                f"{source}::synthetic",
                torch.ones(2, 4),
                torch.zeros(2, dtype=torch.long),
                AgriculturalSemantics(task_id=0, task_description="synthetic"),
                pair_id=source,
            ),
            "Is this visible?",
            answer,
            mode,
        )
        for source, answer, mode in (
            ("cddm", "yes extra", "generation"),
            ("plantexpertvqa", "yes", "short"),
        )
    ]
    refs = reference_rows(samples)
    selected = [
        {
            "sample_id": s.stage2.sample_id,
            "prompt_sha256": runner.prompt_hash(sanitize_sample(s).question),
        }
        for s in samples
    ]
    baseline = [{"sample_id": s.stage2.sample_id, "prediction": "yes extra"} for s in samples]
    original = tmp_path / "original"
    original.mkdir()
    runner.write(original / "private_predictions.json", {"candidate_correct": baseline})
    raw = {
        f"seed{seed}_min{minimum}": [
            {"sample_id": s.stage2.sample_id, "prediction": "yes extra" if minimum == 2 else "yes"}
            for s in samples
        ]
        for seed in runner.SEEDS
        for minimum in (2, 1)
    }
    trace = [
        {
            "kind": "gen",
            "arm": f"seed{seed}_min{minimum}",
            "condition": "correct",
            "position": i,
            "stage2": 1,
            "lm": 2,
        }
        for seed in runner.SEEDS
        for minimum in (2, 1)
        for i in range(2)
    ]
    budget_function = runner.trace_budget
    monkeypatch.setattr(runner, "trace_budget", lambda rows: budget_function(rows, count=2))
    runtime = {
        **runner.trace_budget(trace),
        "gpu_uuid": UUID,
        "peak_reserved_bytes": 0,
        "banks": {
            str(seed): {
                "before": "b" * 64,
                "after": "b" * 64,
                "controls_before": {},
                "controls_after": {},
            }
            for seed in runner.SEEDS
        },
    }
    artifacts = {
        "private_predictions.json": raw,
        "private_references.json": refs,
        "selection.json": {str(seed): selected for seed in runner.SEEDS},
        "request_trace.json": trace,
        "runtime.json": runtime,
    }
    for name, data in artifacts.items():
        (out / name).write_text(json.dumps(data))
    seal = {
        "sealed_before_scoring": True,
        "artifacts": {n: runner.digest(out / n) for n in runner.SEALED},
    }
    (out / "measurement_seal.json").write_text(json.dumps(seal))
    receipt = runner.read(out / "completion_receipt.json")
    receipt["measurement_seal_sha256"] = runner.digest(out / "measurement_seal.json")
    (out / "completion_receipt.json").write_text(json.dumps(receipt))
    monkeypatch.setattr(runner, "preflight", lambda *a: (samples, refs))
    monkeypatch.setattr(runner, "verify_run_assets", lambda *a: (value, original))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    result = runner.audit(value, path, tmp_path)
    assert result["status"] == "CPU_AUDIT_PASS" and result["automatic_next_stage"] is False
    assert result["diagnostic_checks"]["both_seed_plant_short_improved"] is True
    assert result["diagnostic_checks"]["no_cddm_task_drop_over_02"] is False
    assert result["per_seed"][str(runner.SEEDS[0])]["plant_short"]["2"]["task_correct"] == 0
    assert result["per_seed"][str(runner.SEEDS[0])]["plant_short"]["1"]["task_correct"] == 1
    assert "per_sample" not in json.dumps(result)
    assert result["promote"] is result["claim_sota"] is False


def test_audit_rejects_failed_receipt_before_scoring(tmp_path, monkeypatch):
    value, path, out = sealed_fixture(tmp_path)
    monkeypatch.setattr(runner, "validate", lambda *a: out)
    runner.write(out / "failure.json", {"synthetic": True})
    monkeypatch.setattr(
        runner, "preflight", lambda *a: pytest.fail("Assets/scoring opened before receipt check")
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(ValueError, match="Failed decode run"):
        runner.audit(value, path, tmp_path)


@pytest.mark.parametrize("drift", [False, True])
def test_model_loading_reseeds_and_checks_full_historical_initialization(
    tmp_path, monkeypatch, drift
):
    from scripts import agrimoe_direct_residual_protocol_v4 as old
    from scripts import run_agrimoe_track_b as source
    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint

    seed = 20261053
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        initial = nn.Linear(2, 2)
        expected = fingerprint(initial.state_dict())
    runner.write(tmp_path / "parent.json", {})
    runner.write(
        tmp_path / "runtime.json",
        {"arms": {"candidate": {"initial_full": "0" * 64 if drift else expected}}},
    )
    bank = {n: torch.ones_like(v) for n, v in initial.state_dict().items()}
    torch.save({"trainable_model": bank}, tmp_path / "candidate.pt")
    record = {
        "seed": seed,
        "checkpoint": {"path": "candidate.pt", "sha256": runner.digest(tmp_path / "candidate.pt")},
    }
    parent = {
        "parent_registration": {
            "path": "parent.json",
            "sha256": runner.digest(tmp_path / "parent.json"),
        }
    }
    monkeypatch.setattr(runner, "verify_run_assets", lambda *a: (parent, tmp_path))
    monkeypatch.setattr(old, "validate", lambda *a: None)
    reseeds = []

    def reseed(value):
        reseeds.append(value)
        torch.manual_seed(value)

    def build(*args):
        model = nn.Linear(2, 2).requires_grad_(False).eval()
        return model, dict(model.state_dict()), None, None, None, None

    monkeypatch.setattr(source, "seed_everything", reseed)
    monkeypatch.setattr(old.shared, "load_parent", build)
    if drift:
        with pytest.raises(ValueError, match="Original full initialization differs"):
            runner.load_model({}, record, tmp_path)
    else:
        model, *_ = runner.load_model({}, record, tmp_path)
        assert all(torch.equal(model.state_dict()[n], v) for n, v in bank.items())
        assert not any(p.requires_grad for p in model.parameters())
    assert reseeds == [seed]

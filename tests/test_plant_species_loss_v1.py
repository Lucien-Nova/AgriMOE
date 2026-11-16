import copy
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from scripts import agrimoe_deterministic_update_v1 as deterministic
from scripts import agrimoe_plant_species_loss_v1 as species
from scripts import agrimoe_replay_evidence_v2 as evidence
from scripts import run_agrimoe_lora_scale_v1 as controller
from scripts import train_agrimoe_direct_residual_formal_v1 as loss_runner
from scripts import train_agrimoe_lora_scale_v1 as worker


@pytest.fixture
def config():
    c = species.d.read(species.ROOT / "configs/development" / (species.TRIAL + ".json"))
    c.update(
        execution_enabled=True,
        source_tree_sha256="a" * 64,
        prepared_data={"path": "/tmp/species-synthetic", "sha256": "b" * 64},
    )
    return c


@pytest.mark.parametrize(
    "field",
    [
        "schema",
        "identity",
        "weight",
        "normalization",
        "budget",
        "sampling",
        "roles",
        "gpu",
        "enabled",
        "parent",
        "generation",
        "scope",
        "rejected",
        "execution",
        "gates",
    ],
)
def test_registration_refuses_weight_sampling_scope_and_budget_drift(config, field):
    worker.validate(config, True)
    assert worker.registered_gpus(config) == species.GPU_UUIDS
    if field == "schema":
        config["schema"] = "invalid"
    elif field == "identity":
        config["experiment_id"] = species.prior.TRIAL
    elif field == "weight":
        config["loss_weighting"]["candidate_species_raw_weight"] = 2.0
    elif field == "normalization":
        config["loss_weighting"]["candidate_mean_raw_weight"] = 1.0
    elif field == "budget":
        config["budget"]["automatic_retries"] = 1
    elif field == "sampling":
        config["sampling"]["candidate_species"] = "frequency weighted"
    elif field == "roles":
        config["training"]["roles"] = ["lora", "bridge"]
    elif field == "gpu":
        config["resource"]["gpu_uuids"]["candidate"] = species.GPU_UUIDS["control"]
    elif field == "enabled":
        config["execution_enabled"] = False
    elif field == "parent":
        config["continuation_parent"]["sha256"] = "f" * 64
    elif field == "generation":
        config["generation"]["min_new_tokens"] = 2
    elif field == "scope":
        config["scope"]["test_access"] = True
    elif field == "rejected":
        config["name_sampling_audit"]["sha256"] = "f" * 64
    elif field == "execution":
        config["execution"]["mode"] = "serial_arms"
    else:
        config["evaluation_gates"]["species_primary_not_lower_than_parent"] = False
    with pytest.raises(ValueError):
        worker.validate(config, True)


def synthetic_records():
    records = [{"old_index": i, "source": "cddm", "task": i % 6} for i in range(11999)]
    records += [
        {"old_index": 11999 + i, "source": "plantexpertvqa", "task": i % 6} for i in range(12000)
    ]
    keys = {
        str(i): f"{i % 17:064x}"
        for i, r in enumerate(records)
        if (r["source"], r["task"]) == ("plantexpertvqa", 1)
    }
    return records, keys


def test_same_full_schedule_original_distribution_and_exact_weight_normalization():
    records, keys = synthetic_records()
    plans = species.matched_plans(records, keys)
    assert plans["control"] == plans["candidate"]
    assert len(plans["control"]) == 512
    assert all(len(b) == 32 for b in plans["control"])
    for arm, batches in plans.items():
        weights = [
            species.ce_weight(arm, records[i]["source"], records[i]["task"], species.LOSS_WEIGHTING)
            for b in batches
            for i in b
        ]
        assert sum(weights) / len(weights) == pytest.approx(1.0)
    flat = [i for b in plans["control"] for i in b]
    assert sum(records[i]["source"] == "cddm" for i in flat) == 2137
    assert (
        sum((records[i]["source"], records[i]["task"]) == ("plantexpertvqa", 1) for i in flat)
        == 2375
    )
    # Name strings/frequencies are diagnostic metadata, not inputs to this row schedule.
    changed = {k: "e" * 64 for k in keys}
    assert species.matched_plans(records, changed) == plans


def real_loss_fixture():
    from test_decoder_lora_v1 import Model
    from test_training_targets_v1 import tokenizer

    model = Model()
    model.tokenizer = tokenizer()
    batch = SimpleNamespace(
        stage2=SimpleNamespace(value=torch.ones(1, 3, 4)), questions=("q",), answers=("a",)
    )
    return model, batch


def test_actual_ce_weight_changes_gradient_without_scaling_auxiliary(monkeypatch):
    from scripts import agrimoe_visual_semantic_targets_v1 as semantic

    model, batch = real_loss_fixture()
    monkeypatch.setattr(semantic, "alignment_loss", lambda visual, *args: visual.square().mean())
    raw, details = loss_runner._ce_loss(model, batch, ("a",), semantic=(None, None))
    weight = species.ce_weight("candidate", "plantexpertvqa", 1, species.LOSS_WEIGHTING)
    weighted, observed = loss_runner._ce_loss(
        model, batch, ("a",), semantic=(None, None), ce_weight=weight
    )
    assert observed["ce"] == details["ce"]
    assert observed["auxiliary"] == details["auxiliary"]
    assert observed["answer_token_ids"] == [[2, 3]]
    assert observed["total"] == pytest.approx(
        weight * observed["ce"] + 0.1 * observed["auxiliary"], rel=3e-6
    )
    param = model.language_model.lora_adapter.weight
    raw_grad = torch.autograd.grad(raw, param, retain_graph=True)[0]
    weighted_grad = torch.autograd.grad(weighted, param)[0]
    assert torch.allclose(weighted_grad, raw_grad * weight, atol=1e-6, rtol=1e-5)
    assert not torch.allclose(weighted_grad, raw_grad)


@pytest.mark.parametrize("weight", [float("nan"), float("inf"), -1.0, 0.0, True])
def test_actual_loss_rejects_nonfinite_nonpositive_or_boolean_weight(weight):
    model, batch = real_loss_fixture()
    with pytest.raises(ValueError, match="CE weight"):
        loss_runner._ce_loss(model, batch, ("a",), ce_weight=weight)


@pytest.mark.parametrize("drift", [None, "weight", "missing_weight", "loss", "source"])
def test_receipts_reconstruct_actual_weighted_loss_and_reject_tampering(tmp_path, drift):
    weight = species.ce_weight("candidate", "plantexpertvqa", 1, species.LOSS_WEIGHTING)
    expected = {
        "sample_id": "fixture",
        "answer_token_ids": [1, 2],
        "visual_sha256": "a" * 64,
        "semantic_target": None,
        "table_sha256": None,
    }
    row = {
        **expected,
        "position": 0,
        "ce": 2.0,
        "auxiliary": 0.5,
        "ce_weight": weight,
        "total": 2 * weight + 0.05,
    }
    record = {"source": "plantexpertvqa", "task": 1, "expected": expected}
    if drift == "weight":
        row["ce_weight"] = 1.0
    elif drift == "missing_weight":
        row.pop("ce_weight")
    elif drift == "loss":
        row["total"] = 2.05
    elif drift == "source":
        record["source"] = "cddm"
    (tmp_path / "reports.jsonl").write_text(json.dumps({"micro_losses": [row["total"]]}) + "\n")
    (tmp_path / "target_receipts.jsonl").write_text(json.dumps(row) + "\n")
    if drift:
        with pytest.raises(ValueError):
            controller.check_receipts(
                tmp_path, [record], [[0]], loss_weighting=species.LOSS_WEIGHTING, arm="candidate"
            )
    else:
        controller.check_receipts(
            tmp_path, [record], [[0]], loss_weighting=species.LOSS_WEIGHTING, arm="candidate"
        )


def test_real_training_loop_records_weights_and_preserves_frozen_parameters(tmp_path, monkeypatch):
    from test_lora_scale_run_v1 import Counter, TinyBatch, TinyModel, sample

    model = TinyModel()
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(worker, "training_batch", lambda samples, collator: TinyBatch(samples))

    def loss(model, batch, answers, auxiliary, *, ce_weight):
        raw = model.lora.square().sum()
        value = raw * ce_weight
        return value, {
            "answer_token_ids": [[1, 2]],
            "ce": float(raw.detach()),
            "auxiliary": 0.0,
            "total": float(value.detach()),
            "ce_weight": ce_weight,
        }

    monkeypatch.setattr(worker.training, "_ce_loss", loss)
    frozen = model.frozen.detach().clone()
    samples = [sample("plantexpertvqa::fixture", task=1)]
    with deterministic.strict_determinism():
        states = worker.train(
            model,
            ["lora"],
            samples,
            [[0]],
            Counter(),
            "candidate",
            {"spec": {"classes": {}}, "tables": {}},
            tmp_path,
            {"lora": model.lora.detach().clone(), "frozen": frozen},
            None,
            device="cpu",
            loss_weighting=species.LOSS_WEIGHTING,
        )
    row = json.loads((tmp_path / "target_receipts.jsonl").read_text())
    assert row["ce_weight"] == species.ce_weight(
        "candidate", "plantexpertvqa", 1, species.LOSS_WEIGHTING
    )
    assert torch.equal(model.frozen, frozen)
    assert float(states["lora"]["step"]) == 1
    record = {
        "source": "plantexpertvqa",
        "task": 1,
        "expected": {
            k: row[k]
            for k in (
                "sample_id",
                "answer_token_ids",
                "visual_sha256",
                "semantic_target",
                "table_sha256",
            )
        },
    }
    controller.check_receipts(
        tmp_path, [record], [[0]], loss_weighting=species.LOSS_WEIGHTING, arm="candidate"
    )


def test_gates_require_parent_retention_and_unweighted_token_f1():
    p = {
        "dataset_task": {"plantexpertvqa::1": 0.6, "cddm::5": 0.8},
        "dataset": {"plantexpertvqa": 0.6},
        "macro_dataset_task": 0.6,
        "micro": 0.6,
    }
    metrics = {
        arm: {
            "primary": copy.deepcopy(p),
            "by_dataset": {"plantexpertvqa": {"micro": {"token_f1": 0.7}}},
        }
        for arm in ("baseline", "control", "candidate")
    }
    metrics["candidate"]["primary"]["dataset_task"]["plantexpertvqa::1"] = 0.63
    assert all(all(x.values()) for x in species.checks(metrics).values())
    metrics["baseline"]["primary"]["dataset_task"]["plantexpertvqa::1"] = 0.65
    assert not species.checks(metrics)["retention"]["species_primary_ge_parent"]
    metrics["candidate"]["by_dataset"]["plantexpertvqa"]["micro"]["token_f1"] = 0.69
    assert not species.checks(metrics)["retention"]["plant_pure_token_f1_ge_control"]


def test_parallel_controller_verifies_both_historical_baselines_before_training(
    config, tmp_path, monkeypatch
):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with deterministic.strict_determinism():
        snapshot = evidence.execution_snapshot()
    root, fixtures, expected = tmp_path / "run", tmp_path / "fixtures", tmp_path / "expected"
    expected.mkdir()
    species.d.write(expected / "generation_inputs.json", [])
    for arm in species.prior.data.ARMS:
        out = fixtures / arm
        out.mkdir(parents=True)
        values = {
            "setup.json": {"initial_full": "same"},
            "baseline_predictions.json": [],
            "baseline_inputs.json": [],
            "baseline_runtime.json": {
                "before_model": "same",
                "after_model": "same",
                "before_controls": {},
                "after_controls": {},
                "before_execution": snapshot,
                "after_execution": snapshot,
            },
        }
        for n, v in values.items():
            species.d.write(out / n, v)
        worker.seal_directory(out, "baseline_seal.json", list(controller.BASELINE_FILES))
    path = tmp_path / "config.json"
    species.d.write(path, config)
    monkeypatch.setattr(worker, "validate", lambda c, ready=False: root)
    monkeypatch.setattr(controller, "preflight", lambda c, p: ({"fixture": True}, expected))
    monkeypatch.setattr(controller, "audit", lambda c, p: {"fixture_audit": True})
    verified = []
    monkeypatch.setattr(species.prior, "verify_parent_baseline", lambda c, v: verified.append(v))
    code = """
import hashlib,json,os,shutil,sys,time
from pathlib import Path
out,fixture=Path(sys.argv[1]),Path(sys.argv[2])
for p in fixture.iterdir():shutil.copyfile(p,out/p.name)
(out/'observed_gpu.json').write_text(json.dumps(os.environ['CUDA_VISIBLE_DEVICES']))
while not (out.parent/'baseline_barrier.json').exists():time.sleep(.01)
(out/'measurement_seal.json').write_text(json.dumps({'observed_gpu.json':hashlib.sha256((out/'observed_gpu.json').read_bytes()).hexdigest()}))
"""
    monkeypatch.setattr(
        controller,
        "worker_command",
        lambda p, sha, arm: [sys.executable, "-c", code, str(root / arm), str(fixtures / arm)],
    )
    assert controller.run(config, path) == {"fixture_audit": True}
    assert len(verified) == 2
    for arm, uuid in species.GPU_UUIDS.items():
        assert json.loads((root / arm / "observed_gpu.json").read_text()) == uuid
        assert species.d.read(root / arm / "completion_receipt.json")["exit_code"] == 0


def test_worker_refuses_new_gpu_occupant_before_cuda_initialization(config, tmp_path, monkeypatch):
    from scripts import tune_agrimoe_regularizer_lifecycle_v1 as resources

    root, arm = tmp_path / "run", "candidate"
    out = root / arm
    out.mkdir(parents=True)
    path = tmp_path / "config.json"
    species.d.write(path, config)
    (root / "registration.json").write_bytes(path.read_bytes())
    monkeypatch.setattr(worker, "validate", lambda c, ready=False: root)
    monkeypatch.setattr(worker, "tree_digest", lambda: config["source_tree_sha256"])
    monkeypatch.setenv("AGRIMOE_SCALE_WORKER", str(out))
    resource_calls, cuda_calls = [], []

    def occupied(c):
        resource_calls.append(c)
        raise ValueError("new GPU occupant")

    monkeypatch.setattr(resources, "check_gpu_resource", occupied)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: cuda_calls.append(i))
    with (root / "launcher.lock").open("x") as lease:
        monkeypatch.setenv("AGRIMOE_SCALE_LEASE", str(lease.fileno()))
        with pytest.raises(ValueError, match="new GPU occupant"):
            worker.worker(config, path, arm)
    assert cuda_calls == []
    assert resource_calls[0]["gpu_uuid"] == species.GPU_UUIDS[arm]
    assert resource_calls[0]["require_no_compute_apps"] is True

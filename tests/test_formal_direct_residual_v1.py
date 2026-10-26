from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import agrimoe_accumulated_step_v1 as accumulated
from scripts import agrimoe_formal_residual_v1 as contract

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = (
    ROOT / "configs/formal_comparisons/stage3/agrimoe_direct_residual_full_20261026_v2.json"
)


def config():
    return json.loads(CONFIG_PATH.read_text())


def test_formal_registration_is_closed_and_validates_without_opening_model():
    value = config()
    value["execution_enabled"] = False
    value["approved_by_user"] = False
    assert value["independent_confirmation"] is False
    with pytest.raises(ValueError, match="Execution not authorized"):
        contract.validate(value, ready=True)
    assert contract.validate(value, ready=False) == ROOT / value["output_root"]


def test_formal_schedule_has_four_epochs_and_a_real_tail():
    batches = contract.schedule(20261052)
    assert len(batches) == 752
    assert sum(map(len, batches)) == 95_996
    assert sum(len(batch) == 128 for batch in batches) == 748
    assert sum(len(batch) == 63 for batch in batches) == 4
    assert contract.schedule(20261052) == batches
    assert contract.schedule(20261053) != batches


def test_formal_trace_counts_actual_tail_and_rejects_wrong_order():
    batches = [[0, 1], [2, 3], [4]]
    trace = []
    trace.extend(
        {
            "kind": "gen",
            "arm": "parent",
            "condition": "correct",
            "position": i,
            "stage2": 1,
            "lm": 1,
        }
        for i in range(1)
    )
    for arm in contract.ARMS:
        trace.extend(
            {
                "kind": "train",
                "arm": arm,
                "condition": "correct",
                "position": i,
                "stage2": 1,
                "lm": 1,
            }
            for i in range(5)
        )
        trace.extend(
            {"kind": "gen", "arm": arm, "condition": condition, "position": 0, "stage2": 1, "lm": 2}
            for condition in ("correct", "zero_visual", "wrong_visual")
        )
    budget = contract.validate_trace(trace, batches, 1)
    assert budget == {
        "optimizer_updates": 6,
        "backward_calls": 10,
        "stage2_forwards": len(trace),
        "generation_requests": 7,
        "generation_lm_forwards": 13,
    }
    trace[1]["position"] = 99
    with pytest.raises(ValueError, match="Request identity"):
        contract.validate_trace(trace, batches, 1)


def test_seal_and_completion_receipt_are_required_and_tamper_evident(tmp_path):
    value = config()
    trial = value["trials"][0]
    output = tmp_path / trial["trial_id"]
    output.mkdir()
    value["resource"].update(seconds_per_trial=7200, total_reserved_seconds=21600)
    contract.write(output / "registration.json", value)
    config_sha = contract.digest(output / "registration.json")
    contract.write(
        output / "provenance.json",
        {
            "config_sha256": config_sha,
            "source_tree_sha256": value["source_tree_sha256"],
            "trial": trial,
        },
    )
    for name in contract.SEALED:
        if name in {"registration.json", "provenance.json"}:
            continue
        (output / name).write_bytes(b"sealed test artifact\n")
    contract.seal(output)
    contract.write(
        output / "completion_receipt.json",
        {
            "trial_id": trial["trial_id"],
            "config_sha256": config_sha,
            "elapsed_seconds": 1.0,
            "exit_code": 0,
            "launcher_succeeded": True,
            "provenance_sha256": contract.digest(output / "provenance.json"),
            "measurement_seal_sha256": contract.digest(output / "measurement_seal.json"),
        },
    )
    assert contract.verify(output, value, trial, config_sha)["launcher_succeeded"] is True
    (output / "runtime.json").write_bytes(b"tampered\n")
    with pytest.raises(ValueError, match="Sealed artifact changed"):
        contract.verify(output, value, trial, config_sha)


def test_accumulated_step_audit_supports_registered_tail():
    import torch

    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    step = accumulated.AccumulatedStepAudit(model, optimizer, ["weight", "bias"])
    report = step.step(
        lambda: (model(torch.ones(1, 1)).square().mean() for _ in range(2)), micro_count=2
    )
    assert report["backward_calls"] == 2
    assert len(report["micro_losses"]) == 2


def test_formal_real_optimizer_targets_semantics_and_resealed_tamper(tmp_path):
    """Exercise real formal train_arm and CPU evidence reconstruction on tiny tensors."""
    from types import SimpleNamespace

    import torch
    from test_direct_visual_residual_v4 import Model
    from torch import nn

    from agrimoe.data import (
        AgriculturalSemantics,
        ConceptVocabulary,
        Stage2Sample,
        VisionLanguageCollator,
        VisionLanguageSample,
    )
    from agrimoe.data.semantics import CONCEPT_FIELDS
    from scripts import train_agrimoe_direct_residual_formal_v1 as runner
    from scripts.audit_agrimoe_direct_residual_formal_v1 import check_evidence
    from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint
    from scripts.diagnose_agrimoe_visual_dependence import transform_stage2_sample
    from scripts.train_agrimoe_mean_residual_v1 import Requests

    class Stage(nn.Module):
        def forward(self, batch):
            return {"predictions": {"projected_queries": batch.visual_tokens}}

    model = Model().eval()
    model.stage2_model = Stage()
    model.tokenizer = SimpleNamespace(eos_token_id=3, encode=lambda text, **kwargs: [2])
    parent = {n: v.detach().clone() for n, v in model.state_dict().items()}
    roles = {
        "bridge": ["bridge.weight", "bridge.bias"],
        "lora": ["language_model.lora_adapter.weight"],
    }
    collator = VisionLanguageCollator(
        ConceptVocabulary("synthetic", {k: () for k in CONCEPT_FIELDS})
    )

    def sample(index, task, answer, split):
        return VisionLanguageSample(
            Stage2Sample(
                f"cddm::{split}{index}",
                torch.arange(12).float().reshape(3, 4) + index,
                torch.zeros(3, dtype=torch.long),
                AgriculturalSemantics(task_id=task),
                pair_id=f"{split}{index}",
            ),
            "Which crop is shown?",
            answer,
        )

    train = [sample(1, 1, "this is an apple leaf.", "train"), sample(2, 0, "crop", "train")]
    dev = [sample(i, 0, "crop", "dev") for i in (3, 4)]
    classes = ["apple"] + [f"class{i}" for i in range(7)]
    spec = {"classes": {s: classes for s in ("cddm", "plantexpertvqa")}}
    tables = {
        s: torch.nn.functional.normalize(torch.arange(32).float().reshape(8, 4) + 1, dim=-1)
        for s in spec["classes"]
    }
    torch.save(
        {"trainable_model": parent, "initial_fingerprint": fingerprint(parent)},
        tmp_path / "initial_bank.pt",
    )
    torch.save({"spec": spec, "tables": tables}, tmp_path / "private_semantic_targets.pt")
    value = config()
    value["training"] = {**value["training"], "epochs": 1, "gradient_accumulation": 2}
    trial = value["trials"][0]
    batches = contract.schedule(trial["seed"], 2, 1, 2)
    reports, receipts, runtime = {}, {}, {"arms": {}}
    for arm in contract.ARMS:
        model.load_state_dict(parent)
        for p in model.parameters():
            p.grad = None
        active = runner._active_names(model, roles, arm, parent)
        before = fingerprint({n: parent[n] for n in active})
        with Requests(model) as requests:
            reports[arm], receipts[arm], states = runner.train_arm(
                model,
                active,
                train,
                collator,
                requests,
                arm,
                trial["seed"],
                "cpu",
                spec,
                tables,
                batches=batches,
            )
        values = {n: v.detach().clone() for n, v in model.state_dict().items()}
        torch.save({"trainable_model": values, "optimizer_states": states}, tmp_path / f"{arm}.pt")
        runtime["arms"][arm] = {
            "active_names": active,
            "optimizer_steps": len(batches),
            "sample_exposures": 2,
            "frozen_before": "same",
            "frozen_after": "same",
            "initial_full": "same",
            "active_before": before,
            "active_after": fingerprint({n: values[n] for n in active}),
        }
    order = [i for b in batches for i in b]
    contract.write(
        tmp_path / "private_training.json",
        {
            "reports": reports,
            "target_receipts": receipts,
            "order": order,
            "train_count": 2,
            "sample_exposures": 2,
        },
    )
    assert {r["semantic_target"] for r in receipts["candidate"]} == {None, 0}
    trace = []
    for arm in ("parent",) + contract.ARMS:
        if arm != "parent":
            trace.extend(
                {
                    "kind": "train",
                    "arm": arm,
                    "condition": "correct",
                    "position": i,
                    "stage2": 1,
                    "lm": 1,
                }
                for i in range(2)
            )
        for condition in (
            ("correct",) if arm == "parent" else ("correct", "zero_visual", "wrong_visual")
        ):
            trace.extend(
                {
                    "kind": "gen",
                    "arm": arm,
                    "condition": condition,
                    "position": i,
                    "stage2": 1,
                    "lm": 1,
                }
                for i in range(2)
            )
    runtime.update(contract.validate_trace(trace, batches, 2))
    runtime.update(gpu_uuid=trial["gpu_uuid"], peak_reserved_bytes=0)
    contract.write(tmp_path / "runtime.json", runtime)
    contract.write(tmp_path / "request_trace.json", trace)
    contract.write(tmp_path / "private_references.json", contract.reference_rows(dev))
    donors = contract.donor_indices(dev)
    contract.write(
        tmp_path / "private_donors.json",
        {sid: dev[i].stage2.sample_id for sid, i in donors.items()},
    )
    visuals = []
    from scripts.agrimoe_plant_answer_pack_v1 import visual_sha

    for group in contract.GROUPS:
        arm, condition = group.split("_", 1)
        for i, s in enumerate(dev):
            transformed = transform_stage2_sample(
                s, condition, source=dev[donors[s.stage2.sample_id]]
            )
            visuals.append(
                {
                    "arm": arm,
                    "condition": condition,
                    "position": i,
                    "sample_id": s.stage2.sample_id,
                    "visual_sha256": visual_sha(transformed),
                }
            )
    contract.write(tmp_path / "private_visual_receipts.json", visuals)
    contract.write(
        tmp_path / "private_predictions.json",
        {
            g: [{"sample_id": s.stage2.sample_id, "prediction": "crop"} for s in dev]
            for g in contract.GROUPS
        },
    )
    args = (
        tmp_path,
        value,
        trial,
        {"train": train, "calibration": dev},
        parent,
        roles,
        model.tokenizer,
        spec,
        tables,
    )
    assert check_evidence(*args)["backward_calls"] == 4
    data = contract.read(tmp_path / "private_training.json")
    data["target_receipts"]["candidate"][0]["answer_token_ids"] = [7, 3]
    (tmp_path / "private_training.json").unlink()
    contract.write(tmp_path / "private_training.json", data)
    with pytest.raises(ValueError, match="Original target receipt"):
        check_evidence(*args)


def test_donors_do_not_read_answers_and_overlap_is_rejected():
    from types import SimpleNamespace

    class Sample:
        def __init__(self, sid, pair):
            self.stage2 = SimpleNamespace(
                sample_id=sid, pair_id=pair, semantics=SimpleNamespace(task_id=0)
            )

        @property
        def answer(self):
            raise AssertionError("donor selection must not inspect answers")

    values = [Sample("cddm::b", "b"), Sample("cddm::a", "a")]
    assert contract.donor_indices(values) == {"cddm::b": 1, "cddm::a": 0}
    with pytest.raises(ValueError, match="overlap"):
        contract.validate_samples(values, values)


def test_pilot_trace_updates_are_not_silently_ignored():
    from scripts.audit_agrimoe_direct_visual_residual_v4 import expected_trace

    assert len(expected_trace()) == 1136
    trace = expected_trace(train_rows=3, probe_rows=2, updates=5)
    assert sum(row[0] == "train" for row in trace) == 40
    assert sum(row[0] == "gen" for row in trace) == 14
    with pytest.raises(ValueError, match="Trace dimensions"):
        expected_trace(updates=True)


@pytest.mark.parametrize("mode", ["success", "exit_failure", "timeout", "no_seal", "unlimited"])
def test_launcher_receipt_is_from_process_exit_not_worker_claim(tmp_path, monkeypatch, mode):
    import subprocess

    from scripts import diagnose_agrimoe_prefix_ablation_v1 as prefix
    from scripts import diagnose_agrimoe_update_stability_v1 as legacy
    from scripts import train_agrimoe_direct_residual_formal_v1 as runner
    from scripts import tune_agrimoe_regularizer_lifecycle_v1 as resource

    value = config()
    value["resource"].update(seconds_per_trial=7200, total_reserved_seconds=21600)
    if mode == "unlimited":
        value["resource"].update(
            seconds_per_trial=None, total_reserved_seconds=None, wall_time_unlimited=True
        )
    value["source_tree_sha256"] = "a" * 64
    value.update(
        execution_enabled=True, approved_by_user=True, authorization_reference="synthetic only"
    )
    trial = value["trials"][0]
    value["output_root"] = "outputs/synthetic"
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(contract, "ROOT", tmp_path)
    monkeypatch.setattr(prefix, "_clean_git", lambda *a: None)
    monkeypatch.setattr(legacy, "tree_digest", lambda: value["source_tree_sha256"])
    monkeypatch.setattr(resource, "check_gpu_resource", lambda *a: None)
    monkeypatch.setattr(
        contract,
        "controller_provenance",
        lambda *a: {"controller_commit": "d" * 40, "controller_plan_sha256": "e" * 64},
    )
    config_path = tmp_path / "config.json"
    contract.write(config_path, value)
    output = tmp_path / value["output_root"] / trial["trial_id"]
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **kw: "c" * 40)
    events = []

    class Process:
        pid = 123456
        returncode = None

        def __init__(self, *args, **kw):
            assert not (output / "completion_receipt.json").exists()
            assert kw["env"]["CUDA_VISIBLE_DEVICES"] == trial["gpu_uuid"]
            events.append("worker")
            if mode in ("success", "unlimited"):
                contract.write(output / "measurement_seal.json", {"synthetic": True})
                events.append("seal")

        def wait(self, timeout=None):
            if mode == "unlimited":
                assert timeout is None
            if mode == "timeout" and timeout is not None:
                raise subprocess.TimeoutExpired("synthetic", timeout)
            self.returncode = 2 if mode == "exit_failure" else 0
            events.append("exit")
            return self.returncode

        def poll(self):
            return self.returncode

    monkeypatch.setattr(runner.subprocess, "Popen", Process)
    monkeypatch.setattr(runner.os, "killpg", lambda *a: events.append("kill"))

    def invoke():
        return runner.run(
            value, trial, config_path, contract.digest(config_path), trial["gpu_uuid"]
        )

    if mode in ("success", "unlimited"):
        invoke()
    elif mode == "timeout":
        with pytest.raises(subprocess.TimeoutExpired):
            invoke()
    else:
        with pytest.raises((ValueError, RuntimeError)):
            invoke()
    receipt = contract.read(output / "completion_receipt.json")
    assert receipt["launcher_succeeded"] is (mode in ("success", "unlimited"))
    assert (output / "failure.json").exists() is (mode not in ("success", "unlimited"))
    if mode in ("success", "unlimited"):
        assert events == ["worker", "seal", "exit"]
        assert receipt["measurement_seal_sha256"] == contract.digest(
            output / "measurement_seal.json"
        )
    with pytest.raises(ValueError, match="No overwrite"):
        invoke()


def test_full_2283_three_seed_aggregate_and_missing_seed_barrier(tmp_path, monkeypatch):
    from scripts import aggregate_agrimoe_direct_residual_formal_v1 as aggregate
    from scripts import evaluate_uft_r2s_w24_development_answer_modes as metrics

    value = config()
    monkeypatch.setattr(contract, "ROOT", tmp_path)
    config_path = tmp_path / "config.json"
    contract.write(config_path, value)
    root = tmp_path / value["output_root"]
    root.mkdir(parents=True)
    output = root / "development_summary.json"
    references = [
        {
            "sample_id": f"cddm::{i}",
            "dataset": "cddm",
            "task_category": "0",
            "answer_mode": "generation",
            "reference": "private_ref",
            "options": [],
            "valid_letters": [],
        }
        for i in range(2283)
    ]
    events = []

    def audit(config, trial, *args):
        events.append("audit")
        if len(events) == 3 and not (root / trial["trial_id"]).exists():
            raise FileNotFoundError("missing seed")
        return {"status": "CPU_AUDIT_PASS", "trial_id": trial["trial_id"]}

    def score(rows):
        assert events[:3] == ["audit"] * 3
        assert len(rows) == 2283
        events.append("score")
        return {
            "primary": {k: 0.5 for k in ("macro_dataset_task", "macro_answer_mode", "micro")},
            "overall": {"per_sample": [{"prediction": "private_raw", "reference": "private_ref"}]},
        }

    monkeypatch.setattr(aggregate, "audit", audit)
    monkeypatch.setattr(metrics, "grouped_metrics", score)
    for trial in value["trials"][:2]:
        directory = root / trial["trial_id"]
        directory.mkdir()
        contract.write(directory / "private_references.json", references)
        contract.write(
            directory / "private_predictions.json",
            {
                g: [
                    {"sample_id": row["sample_id"], "prediction": "private_raw"}
                    for row in references
                ]
                for g in contract.GROUPS
            },
        )
    with pytest.raises(FileNotFoundError, match="missing seed"):
        aggregate.aggregate(value, config_path, root, output)
    assert events == ["audit"] * 3 and not output.exists()
    last = root / value["trials"][-1]["trial_id"]
    import shutil

    shutil.copytree(root / value["trials"][0]["trial_id"], last)
    events.clear()
    result = aggregate.aggregate(value, config_path, root, output)
    assert len(result["seeds"]) == 3 and result["sample_count"] == 2283
    assert result["across_seed_primary"]["candidate_correct"]["micro"] == {
        "mean": 0.5,
        "sample_std": 0.0,
    }
    assert "private_ref" not in output.read_text() and "private_raw" not in output.read_text()
    assert result["promote"] is False
    with pytest.raises(ValueError, match="fresh aggregate"):
        aggregate.aggregate(value, config_path, root, output)


def test_unlimited_authorization_keeps_finite_workload_and_valid_elapsed():
    value = config()
    value.update(execution_enabled=True, approved_by_user=True, authorization_reference="synthetic")
    value["source_tree_sha256"] = "a" * 64
    value["resource"].update(
        seconds_per_trial=None, total_reserved_seconds=None, wall_time_unlimited=False
    )
    with pytest.raises(ValueError, match="explicit authorization"):
        contract.validate(value, ready=True)
    value["resource"]["wall_time_unlimited"] = True
    contract.validate(value, ready=True)
    assert contract.elapsed_allowed(value, 365 * 24 * 3600)
    for invalid in (float("nan"), float("inf"), -1, True):
        assert not contract.elapsed_allowed(value, invalid)
    value["training"] = {**value["training"], "epochs": 5}
    with pytest.raises(ValueError, match="Fixed formal recipe"):
        contract.validate(value, ready=True)


def test_controller_registration_binding_and_tamper(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    controller = tmp_path / "autoresearch"
    (controller / "plans").mkdir(parents=True)
    value = config()
    plan = {
        "execution_enabled": True,
        "approved_by_user": True,
        "campaign_id": value["campaign_id"],
        "runtime_registration_sha256": "a" * 64,
        "source_tree_sha256": value["source_tree_sha256"],
        "trials": value["trials"],
        "resource": value["resource"],
        "test_native_access": False,
    }
    path = project / value["controller_plan"]
    contract.write(path, plan)
    monkeypatch.setattr(contract, "ROOT", project)
    import subprocess

    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "d" * 40)
    bound = contract.controller_provenance(value, "a" * 64)
    assert bound["controller_plan_sha256"] == contract.digest(path)
    plan["test_native_access"] = True
    path.unlink()
    contract.write(path, plan)
    with pytest.raises(ValueError, match="Controller authorization"):
        contract.controller_provenance(value, "a" * 64)

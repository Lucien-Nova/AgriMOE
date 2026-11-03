from __future__ import annotations

import copy
import json
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from agrimoe.data import (
    AgriculturalSemantics,
    ConceptVocabulary,
    Stage2Sample,
    VisionLanguageCollator,
    VisionLanguageSample,
)
from agrimoe.data.semantics import CONCEPT_FIELDS
from scripts import agrimoe_training_targets_v1 as targets
from scripts import train_agrimoe_content_replay_sft_v1 as s
from scripts.audit_agrimoe_direct_residual_formal_v1 import check_reports
from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint

CONFIG = Path(__file__).resolve().parents[1] / "configs/development" / (s.TRIAL + ".json")


def config():
    return s.d.read(CONFIG)


@pytest.mark.parametrize(
    "mutation",
    [
        "seed",
        "roles",
        "updates",
        "lr",
        "semantic",
        "budget",
        "scope",
        "native",
        "generation",
        "gpu",
        "cap",
        "free",
        "timeout",
        "sharing",
        "concurrency",
        "sampling",
        "output",
        "approval",
        "source",
    ],
)
def test_registration_refuses_scientific_and_resource_drift(mutation):
    c = config()
    s.validate(c, True)
    if mutation == "seed":
        c["seed"] = 20261053
    elif mutation == "roles":
        c["training"]["roles"]["candidate"].append("bridge")
    elif mutation == "updates":
        c["training"]["updates_per_arm"] += 1
    elif mutation == "lr":
        c["training"]["shared_lr"] *= 10
    elif mutation == "semantic":
        c["training"]["semantic_weight"] = 0
    elif mutation == "budget":
        c["budget"]["automatic_retries"] = 1
    elif mutation == "scope":
        c["scope"]["test_access"] = True
    elif mutation == "native":
        c["scope"]["native_access"] = True
    elif mutation == "generation":
        c["generation"]["min_new_tokens"] = 2
    elif mutation == "gpu":
        c["resource"]["gpu_uuid"] = "GPU-other"
    elif mutation == "cap":
        c["resource"]["allocator_cap_bytes"] *= 2
    elif mutation == "free":
        c["resource"]["minimum_free_bytes"] = 0
    elif mutation == "timeout":
        c["resource"]["seconds_total"] *= 2
    elif mutation == "sharing":
        c["resource"]["require_no_compute_apps"] = False
    elif mutation == "concurrency":
        c["resource"]["max_concurrent_jobs"] = 2
    elif mutation == "sampling":
        c["sampling"]["cddm_per_batch"] = 8
    elif mutation == "output":
        c["output_dir"] = "../old"
    elif mutation == "approval":
        c["approved_by_user"] = False
    else:
        c["source_tree_sha256"] = ""
    with pytest.raises(ValueError):
        s.validate(c, True)


def toy():
    model = nn.Module()
    model.bridge = nn.Linear(2, 2, bias=False)
    model.lora = nn.Linear(2, 2, bias=False)
    model.frozen = nn.Linear(2, 2, bias=False)
    model.cached_visual_prefix_residual = nn.Module()
    model.cached_visual_prefix_residual.projection = nn.Linear(2, 2, bias=False)
    parent = {n: v.detach().clone() for n, v in model.state_dict().items()}
    return model, parent, {"bridge": ["bridge.weight"], "lora": ["lora.weight"]}


@pytest.mark.parametrize("arm", s.ARMS)
def test_actual_training_loop_has_fresh_adamw_and_preserves_frozen_visual_path(monkeypatch, arm):
    model, parent, roles = toy()
    vocab = ConceptVocabulary("fixture", {k: () for k in CONCEPT_FIELDS})
    sample = VisionLanguageSample(
        Stage2Sample(
            "cddm::fixture",
            torch.ones(1, 2),
            torch.zeros(1, dtype=torch.long),
            AgriculturalSemantics(task_id=0),
        ),
        "Question?",
        "answer",
        "short",
    )
    tokenizer = SimpleNamespace(encode=lambda text, **kw: [2], eos_token_id=3)
    auxiliary_grad = []

    def loss(m, batch, answers, semantic):
        targets.assert_original_answers(batch.answers, answers)
        ids = targets.assert_causal_targets(torch.tensor([[-100, 2, 3]]), tokenizer, answers, 256)
        x = batch.stage2.visual_tokens.squeeze(0)
        visual = m.bridge(x) + m.cached_visual_prefix_residual.projection(x)
        auxiliary = visual.square().mean()
        auxiliary_grad.append(auxiliary.requires_grad)
        ce = (m.lora(visual) - 3).square().mean()
        total = ce + 0.1 * auxiliary
        return total, {
            "ce": float(ce.detach()),
            "auxiliary": float(auxiliary.detach()),
            "total": float(total.detach()),
            "answer_token_ids": ids,
        }

    monkeypatch.setattr(s.training, "_ce_loss", loss)
    requests = SimpleNamespace(begin=lambda *a: None, end=lambda: None)
    for _ in range(2):
        s.d.restore_bank(model, parent)
        names = s.select_arm(model, roles, arm, parent)
        before = fingerprint({n: v for n, v in parent.items() if n not in names})
        reports, receipts, states = s.training.train_arm(
            model,
            names,
            [sample],
            VisionLanguageCollator(vocab),
            requests,
            arm,
            s.SEED,
            "cpu",
            {"classes": {}},
            {},
            batches=[[0, 0]] * 4,
        )
        check_reports(reports, names, states, [2] * 4, s.optimizer_groups(names))
        assert all(float(v["step"]) == 4 for v in states.values())
        assert len(receipts) == 8 and all(r["answer_token_ids"] == [2, 3] for r in receipts)
        values = {n: v.detach().clone() for n, v in model.state_dict().items()}
        meta = {
            "active_names": names,
            "frozen_before": before,
            "frozen_after": fingerprint({n: v for n, v in values.items() if n not in names}),
            "controls_before": {},
            "controls_after": {},
            "active_before": fingerprint({n: parent[n] for n in names}),
            "active_after": fingerprint({n: values[n] for n in names}),
            "active_parameter_count": sum(parent[n].numel() for n in names),
        }
        s.check_checkpoint({"trainable_model": values}, parent, names, roles, meta)
        assert all(torch.equal(values[n], parent[n]) for n in parent if n not in names)
        assert set(states) == set(names)
        assert names == roles["lora"]
        assert torch.equal(values[s.EXTRA_NAME], parent[s.EXTRA_NAME])
        assert torch.equal(values["bridge.weight"], parent["bridge.weight"])
    assert not any(auxiliary_grad)


@pytest.mark.parametrize("mutation", ["frozen", "finite", "topology"])
def test_checkpoint_rejects_frozen_drift_or_invalid_values(mutation):
    model, parent, roles = toy()
    values = {n: v.clone() for n, v in parent.items()}
    values["lora.weight"].add_(1)
    if mutation == "frozen":
        values["bridge.weight"].add_(1)
    elif mutation == "finite":
        values["lora.weight"].fill_(float("nan"))
    else:
        values.pop("frozen.weight")
    with pytest.raises(ValueError):
        s.check_checkpoint({"trainable_model": values}, parent, ["lora.weight"], roles, {})


def trace(batches, dev_count=2):
    rows = [
        {
            "kind": "gen",
            "arm": "baseline",
            "position": i,
            "condition": "correct",
            "stage2": 1,
            "lm": 2,
        }
        for i in range(dev_count)
    ]
    for arm in s.ARMS:
        rows += [
            {
                "kind": "train",
                "arm": arm,
                "position": i,
                "condition": "correct",
                "stage2": 1,
                "lm": 1,
            }
            for i in range(sum(map(len, batches)))
        ]
        rows += [
            {"kind": "gen", "arm": arm, "position": i, "condition": "correct", "stage2": 1, "lm": 2}
            for i in range(dev_count)
        ]
    return rows


def test_trace_counts_one_baseline_and_both_arms():
    q = s.trace_budget(trace([[0, 1], [2, 3]]), {a: [[0, 1], [2, 3]] for a in s.ARMS}, 2)
    assert q == {
        "stage2_forwards": 14,
        "training_lm_forwards": 8,
        "backward_calls": 8,
        "generation_requests": 6,
        "generation_lm_forwards": 12,
    }


@pytest.mark.parametrize("mutation", ["missing", "order", "condition", "extra_lm"])
def test_trace_refuses_unregistered_work(mutation):
    rows = trace([[0]])
    if mutation == "missing":
        rows.pop()
    elif mutation == "order":
        rows[0], rows[2] = rows[2], rows[0]
    elif mutation == "condition":
        rows[0]["condition"] = "wrong_visual"
    else:
        rows[0]["lm"] = 97
    with pytest.raises(ValueError):
        s.trace_budget(rows, {a: [[0]] for a in s.ARMS}, 2)


def metric(plant=0.4, cddm=0.7, short=0.5, overall=0.55, micro=0.55):
    return {
        "primary": {
            "dataset": {"plantexpertvqa": plant},
            "macro_dataset_task": overall,
            "micro": micro,
            "answer_mode": {"short": short},
            "dataset_task": {"cddm::0": cddm},
        }
    }


def test_checks_require_gain_and_retention_vs_both_references():
    m = {
        "baseline": metric(),
        "control": metric(0.41),
        "candidate": metric(0.44, overall=0.56, micro=0.56),
    }
    assert all(all(v.values()) for v in s.checks(m).values())
    m["candidate"] = metric(0.44, cddm=0.67, overall=0.56, micro=0.54)
    checks = s.checks(m)
    assert not checks["baseline"]["cddm_no_task_drop_over_02"]
    assert not checks["control"]["overall_micro_not_lower"]
    m["candidate"] = metric(0.42, overall=0.56, micro=0.56)
    assert not s.checks(m)["control"]["plant_primary_gain_ge_02"]


@pytest.mark.parametrize("mode", ["success", "exit", "missing_seal", "timeout", "signal", "spawn"])
def test_real_cpu_launcher_receipts_own_process_cleanup(tmp_path, monkeypatch, mode):
    c = config()
    resource = copy.deepcopy(s.RESOURCE)
    if mode == "timeout":
        resource["seconds_total"] = 0.05
    c["resource"] = resource
    monkeypatch.setattr(s, "RESOURCE", resource)
    monkeypatch.setattr(s, "ROOT", tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("GH_TOKEN", "synthetic-secret-for-filter-check")
    path = tmp_path / "config.json"
    s.d.write(path, c)
    pro = {
        "config_sha256": s.d.digest(path),
        "source_tree_sha256": c["source_tree_sha256"],
        "gpu_uuid": resource["gpu_uuid"],
    }
    monkeypatch.setattr(s, "provenance", lambda *a: pro)
    monkeypatch.setattr(s, "inputs", lambda *a: None)
    checked = []
    monkeypatch.setattr(s, "check_resource", lambda: checked.append(True))
    body = (
        "import os,json,sys,time,signal; from pathlib import Path; "
        "assert 'GH_TOKEN' not in os.environ; "
        "os.fstat(int(os.environ['AGRIMOE_CONTENT_REPLAY_LEASE'])); "
        "p=Path(os.environ['AGRIMOE_CONTENT_REPLAY_WORKER']); "
    )
    if mode == "success":
        body += "(p/'measurement_seal.json').write_text('{}')"
    elif mode == "exit":
        body += "sys.exit(7)"
    elif mode == "timeout":
        body += "time.sleep(30)"
    elif mode == "signal":
        body += "os.kill(os.getpid(),signal.SIGTERM)"
    else:
        body += "sys.exit(0)"
    monkeypatch.setattr(
        s,
        "worker_command",
        lambda *a: (
            [sys.executable, "-c", body] if mode != "spawn" else ["/no/such/retention-worker"]
        ),
    )
    if mode == "success":
        s.run(c, path, tmp_path)
    else:
        with pytest.raises(ValueError, match="Worker failed"):
            s.run(c, path, tmp_path)
    out = tmp_path / c["output_dir"]
    receipt = s.d.read(out / "completion_receipt.json")
    assert receipt["launcher_succeeded"] == (mode == "success")
    assert receipt["provenance_sha256"] == s.d.digest(out / "provenance.json")
    assert receipt["config_sha256"] == s.d.digest(path)
    assert checked == [True]
    assert (out / "registration.json").read_bytes() == path.read_bytes()
    if mode == "exit":
        assert receipt["exit_code"] == 7
    if mode == "signal":
        assert receipt["exit_code"] == -signal.SIGTERM
    if mode == "timeout":
        assert receipt["error_type"] == "TimeoutExpired" and receipt["exit_code"] < 0
    if mode == "spawn":
        assert receipt["exit_code"] is None
    if mode != "success":
        assert (out / "failure.json").exists()
    with pytest.raises(ValueError, match="No overwrite"):
        s.run(c, path, tmp_path)


def test_audit_fails_before_opening_model_assets(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    c = config()
    monkeypatch.setattr(s, "ROOT", tmp_path)
    out = tmp_path / c["output_dir"]
    out.mkdir(parents=True)
    s.d.write(out / "failure.json", {})
    monkeypatch.setattr(s, "inputs", lambda *a: pytest.fail("Assets opened before receipt gate"))
    with pytest.raises(ValueError, match="Failed retention"):
        s.audit(c, tmp_path / "config.json", tmp_path)


def complete_measurement(tmp_path):
    c = config()
    path = tmp_path / "config.json"
    s.d.write(path, c)
    out = tmp_path / "measurement"
    out.mkdir()
    for name in s.SEALED:
        s.d.write(out / name, {})
    (out / "registration.json").write_bytes(path.read_bytes())
    pro = {
        "source_tree_sha256": c["source_tree_sha256"],
        "config_sha256": s.d.digest(path),
        "gpu_uuid": s.RESOURCE["gpu_uuid"],
    }
    (out / "provenance.json").write_text(json.dumps(pro))
    s.d.write(out / "measurement_seal.json", {n: s.d.digest(out / n) for n in s.SEALED})
    receipt = {
        "launcher_succeeded": True,
        "exit_code": 0,
        "error_type": None,
        "elapsed_seconds": 1.0,
        "config_sha256": s.d.digest(path),
        "provenance_sha256": s.d.digest(out / "provenance.json"),
        "measurement_seal_sha256": s.d.digest(out / "measurement_seal.json"),
    }
    s.d.write(out / "completion_receipt.json", receipt)
    return c, path, out


def test_successful_actual_receipt_and_complete_joint_seal(tmp_path):
    c, path, out = complete_measurement(tmp_path)
    s.verify_measurement(c, path, out)


@pytest.mark.parametrize(
    "mutation",
    ["exit", "elapsed", "nan", "seal_file", "sealed_artifact", "source", "missing_arm", "failure"],
)
def test_measurement_refuses_invalid_receipts_or_unsealed_evidence(tmp_path, mutation):
    c, path, out = complete_measurement(tmp_path)
    if mutation in ("exit", "elapsed", "nan"):
        r = s.d.read(out / "completion_receipt.json")
        if mutation == "exit":
            r["exit_code"] = 7
        elif mutation == "elapsed":
            r["elapsed_seconds"] = 43201
        else:
            r["elapsed_seconds"] = float("nan")
        (out / "completion_receipt.json").write_text(json.dumps(r))
    elif mutation == "seal_file":
        (out / "measurement_seal.json").write_text("{}")
    elif mutation == "sealed_artifact":
        (out / "private_predictions.json").write_text("[]")
    elif mutation == "source":
        c["source_tree_sha256"] = "f" * 64
    elif mutation == "missing_arm":
        (out / "candidate.pt").unlink()
    else:
        s.d.write(out / "failure.json", {})
    with pytest.raises((ValueError, FileNotFoundError)):
        s.verify_measurement(c, path, out)


def test_controller_signal_guard_restores_previous_handler():
    old = signal.getsignal(signal.SIGTERM)
    with s.termination_guard():
        with pytest.raises(InterruptedError):
            signal.raise_signal(signal.SIGTERM)
    assert signal.getsignal(signal.SIGTERM) == old


@pytest.mark.parametrize("mutation", ["none", "prediction", "weight", "topology"])
def test_historical_control_replay_is_exact_not_merely_close(mutation):
    rows = [{"sample_id": "fixture", "prediction": "answer"}]
    bank = {"lora.weight": torch.tensor([1.0])}
    expected = {"predictions": copy.deepcopy(rows), "bank": {"lora.weight": torch.tensor([1.0])}}
    if mutation == "prediction":
        rows[0]["prediction"] = "answer!"
    elif mutation == "weight":
        bank["lora.weight"].add_(1e-6)
    elif mutation == "topology":
        bank["other"] = torch.ones(1)
    if mutation == "none":
        s.assert_control_replay(rows, bank, expected)
    else:
        with pytest.raises(ValueError, match="Historical LoRA control"):
            s.assert_control_replay(rows, bank, expected)


@pytest.mark.parametrize("mutation", ["none", "other_arm", "eos", "position", "loss", "count"])
def test_target_reconstruction_follows_each_arms_distinct_stream(mutation):
    tokenizer = SimpleNamespace(
        encode=lambda answer, **kw: [2] if answer == "first" else [4], eos_token_id=3
    )
    train = [
        VisionLanguageSample(
            Stage2Sample(
                f"cddm::{i}",
                torch.ones(1, 2) * i,
                torch.zeros(1, dtype=torch.long),
                AgriculturalSemantics(task_id=0),
            ),
            "Question?",
            answer,
        )
        for i, answer in enumerate(("first", "second"))
    ]
    targets = {"spec": {"classes": {}}, "tables": {}}
    expected = s.expected_target_receipts(train, [[0] * 32] * 128, tokenizer, targets)
    other = s.expected_target_receipts(train, [[1] * 32] * 128, tokenizer, targets)
    assert len(expected) == len(other) == 4096 and expected[0] != other[0]
    receipts = [
        {**r, "position": i, "ce": 1.0, "auxiliary": 0.0, "total": 1.0}
        for i, r in enumerate(expected)
    ]
    reports = [{"micro_losses": [1.0] * 32} for _ in range(128)]
    if mutation == "other_arm":
        expected = other
    elif mutation == "eos":
        receipts[0]["answer_token_ids"] = [2]
    elif mutation == "position":
        receipts[0]["position"] = 1
    elif mutation == "loss":
        receipts[0]["total"] = 2.0
    elif mutation == "count":
        receipts.pop()
    if mutation == "none":
        s.check_target_receipts(receipts, reports, expected)
    else:
        with pytest.raises(ValueError):
            s.check_target_receipts(receipts, reports, expected)


def test_unequal_arm_train_streams_are_accounted_for_in_trace():
    plans = {"control": [[0, 1]], "candidate": [[2, 3]]}
    counts = s.trace_budget(trace(plans["control"]), plans, 2)
    assert counts["training_lm_forwards"] == 4 and counts["generation_requests"] == 6
    with pytest.raises(ValueError, match="Both registered"):
        s.trace_budget([], {"control": []}, 2)

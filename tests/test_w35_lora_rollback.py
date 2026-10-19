import copy
import hashlib
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from scripts import evaluate_w35_lora_rollback as runner
from scripts import w35_lora_rollback as helper


def snapshots():
    zero = {"lora": torch.tensor([1., 2.]), "bridge": torch.tensor([3., 4.])}
    ten = {"lora": torch.tensor([1.1, 2.1]), "bridge": torch.tensor([3.1, 4.1])}
    phase = {"roles": list(zero), "trainable_tensors": {n: 1 for n in zero},
             "trainable_parameters": {n: 2 for n in zero},
             "trainable_names_sha256": {n: hashlib.sha256(n.encode()).hexdigest() for n in zero}}
    return zero, ten, phase


def test_only_lora_composed_without_mutating_or_aliasing_sources():
    zero, ten, phase = snapshots()
    result, audit = helper.compose_role_rollback(zero, ten, phase, lambda n: n)
    assert torch.equal(result["lora"], zero["lora"])
    assert torch.equal(result["bridge"], ten["bridge"])
    assert audit["rollback_tensor_count"] == audit["changed_from_step10_tensor_count"] == 1
    assert audit["non_lora_step10_exact"] and audit["lora_step0_exact"]
    assert audit["composite_state_sha256"] == helper.state_digest(result)
    result["lora"].add_(100)
    result["bridge"].add_(100)
    assert torch.equal(zero["lora"], torch.tensor([1., 2.]))
    assert torch.equal(ten["bridge"], torch.tensor([3.1, 4.1]))


@pytest.mark.parametrize("defect", ["missing", "shape", "dtype", "nan", "role", "order", "no_op"])
def test_snapshot_contract_rejects_drift(defect):
    zero, ten, phase = snapshots()
    role = "lora"
    if defect == "missing":
        ten.pop("bridge")
    elif defect == "shape":
        ten["bridge"] = ten["bridge"].reshape(1, 2)
    elif defect == "dtype":
        ten["bridge"] = ten["bridge"].to(torch.bfloat16)
    elif defect == "nan":
        ten["bridge"][0] = float("nan")
    elif defect == "role":
        role = "bridge"
    elif defect == "order":
        ten = dict(reversed(list(ten.items())))
    elif defect == "no_op":
        ten["lora"] = zero["lora"].clone()
    with pytest.raises(ValueError):
        helper.compose_role_rollback(zero, ten, phase, lambda n: n, role=role)


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora = torch.nn.Parameter(torch.tensor([1., 2.]))
        self.bridge = torch.nn.Parameter(torch.tensor([3., 4.]))
        self.register_buffer("cache", torch.tensor([0.]))
        self.child = torch.nn.Dropout(.2)
        self.requires_grad_(False).eval()


def test_exact_copy_changes_only_target_and_roundtrips():
    model = Tiny()
    original = {n: p.detach().clone() for n, p in model.named_parameters()}
    before = helper.frozen_guard(model)
    helper.copy_state_exact(model, {"lora": torch.tensor([2., 3.])})
    helper.assert_frozen_guard(model, before, allowed={"lora"})
    with pytest.raises(ValueError):
        helper.assert_frozen_guard(model, before)
    helper.copy_state_exact(model, {"lora": original["lora"]})
    helper.assert_state_exact(model, original)


@pytest.mark.parametrize("defect", ["missing", "shape", "dtype", "empty"])
def test_copy_rejects_before_any_partial_write(defect):
    model = Tiny()
    state = {"lora": torch.tensor([8., 9.]), "bridge": torch.tensor([5., 6.])}
    if defect == "missing":
        state["missing"] = torch.tensor([1.])
    elif defect == "shape":
        state["bridge"] = torch.tensor([1.])
    elif defect == "dtype":
        state["bridge"] = state["bridge"].to(torch.bfloat16)
    else:
        state = {}
    before = helper.frozen_guard(model)
    with pytest.raises(ValueError):
        helper.copy_state_exact(model, state)
    helper.assert_frozen_guard(model, before)


@pytest.mark.parametrize("defect", [
    "buffer", "unrelated_parameter", "child_train", "requires_grad",
])
def test_guard_rejects_buffer_parameter_or_mode_drift(defect):
    model = Tiny()
    before = helper.frozen_guard(model)
    if defect == "buffer":
        model.cache.add_(1)
    elif defect == "unrelated_parameter":
        model.bridge.add_(1)
    elif defect == "child_train":
        model.child.train()
    else:
        model.bridge.requires_grad_(True)
    with pytest.raises(ValueError):
        helper.assert_frozen_guard(model, before, allowed={"lora"})


def fake_prepared(events):
    class Sample:
        def __init__(self, index):
            self.index = index

        @property
        def answer(self):
            assert events["predictions"] == 664
            events["reference_reads"] += 1
            return "gold"

    plans = []
    for index in range(332):
        candidates = [] if index < 239 else ["No", "Yes"]
        plans.append({"sample_id": str(index),
                      "answer_mode": "generation" if not candidates else "short",
                      "question": "Public", "dataset": "dataset", "task_category": "task",
                      "task_id": 1, "options": [], "valid_letters": [],
                      "max_new_tokens": 96 if not candidates else 32,
                      "candidates": {v: candidates for v in runner.source.VARIANTS}})
    return {"records": [{"sample": Sample(i)} for i in range(332)], "plans": plans,
            "collator": object()}


def test_full_raw_case_barrier_and_complete_baseline_replay(tmp_path, monkeypatch):
    events = Counter()
    prepared = fake_prepared(events)
    monkeypatch.setattr(runner, "blind_monitor_batch", lambda sample, collator:
                        SimpleNamespace(to=lambda device: sample.index))

    def predict(model, index, plan, **kwargs):
        events["predictions"] += 1
        assert events["reference_reads"] == 0
        candidates = plan["candidates"]["aligned_native"]
        return ({"prediction": "No" if candidates else "Text", "candidates": candidates,
                 "candidate_scores": [-1., -2.] if candidates else None,
                 "decoder_variant": "aligned_native"},
                {"generation_calls": int(not candidates),
                 "candidate_score_calls": int(bool(candidates))})

    model = Tiny()
    visual = SimpleNamespace(predict_aligned_native=predict)
    raw, audit = runner.predict_case(model, runner.CASES[0], prepared, tmp_path,
                                    torch.device("cpu"), torch, visual, lambda *a, **kw: None)
    assert audit["sample_count"] == 332
    assert audit["high_level_calls"] == {"generation_calls": 239, "candidate_score_calls": 93}
    assert all("reference" not in row for row in raw)
    with pytest.raises(ValueError, match="Both complete"):
        runner.attach_references({runner.CASES[0]: raw}, prepared)
    second, replay_audit = runner.predict_case(
        model, runner.CASES[1], prepared, tmp_path, torch.device("cpu"), torch, visual,
        lambda *a, **kw: None, replay=raw,
    )
    assert replay_audit["baseline_replayed_exactly"]
    both = dict(zip(runner.CASES, (raw, second)))
    bad = copy.deepcopy(both)
    bad[runner.CASES[1]][0]["sample_id"] = "bad"
    with pytest.raises(ValueError, match="identities/order"):
        runner.attach_references(bad, prepared)
    assert events["reference_reads"] == 0
    scored = runner.attach_references(both, prepared)
    assert events["reference_reads"] == 332
    assert all(row["reference"] == "gold" for rows in scored.values() for row in rows)
    assert all("reference" not in row for rows in both.values() for row in rows)


def test_baseline_drift_aborts_without_reference_or_output(tmp_path, monkeypatch):
    events = Counter()
    prepared = fake_prepared(events)
    monkeypatch.setattr(runner, "blind_monitor_batch", lambda sample, collator:
                        SimpleNamespace(to=lambda device: None))
    value = {"prediction": "unexpected", "candidates": [], "candidate_scores": None,
             "decoder_variant": "aligned_native"}
    visual = SimpleNamespace(predict_aligned_native=lambda *a, **kw:
                             (value, {"generation_calls": 1, "candidate_score_calls": 0}))
    with pytest.raises(ValueError, match="baseline drift"):
        runner.predict_case(Tiny(), runner.CASES[0], prepared, tmp_path,
                            torch.device("cpu"), torch, visual, lambda *a, **kw: None,
                            replay=[{**value, "prediction": "expected"}]*332)
    assert not list(tmp_path.iterdir())
    assert events["reference_reads"] == 0


def test_strict_boolean_fields():
    with pytest.raises(ValueError):
        runner.source.require_fields({"parameter_updates": False}, {"parameter_updates": 0}, "test")

"""CPU-only functional checks; no prepare, model loading, CUDA or data access."""
import importlib.util
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
import torch.nn.functional as F

SPEC = importlib.util.spec_from_file_location("connector_crop_alignment", Path(__file__).with_name("run_alignment.py"))
alignment = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(alignment)


@pytest.fixture(autouse=True)
def no_gpu(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("CPU functional tests must not access CUDA")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", forbidden)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", forbidden)


def test_causal_shift_ignores_non_crop_and_eos():
    logits = torch.randn(1, 7, 9, generator=torch.Generator().manual_seed(4), requires_grad=True)
    labels = torch.tensor([[-100, -100, 2, 3, 4, 8, -100]])
    contract = {"input_ids": [2, 3, 4], "crop_indices": [1]}
    loss = alignment.crop_loss(logits, labels, [contract], 8)
    expected = F.cross_entropy(logits[:, 2], torch.tensor([3]))
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert logits.grad[0, 2].abs().sum() > 0
    # Token 3 at label position 3 must use logits position 2, not position 3.
    assert torch.count_nonzero(logits.grad[0, [0, 1, 3, 4, 5, 6]]) == 0
    changed = logits.detach().clone()
    changed[0, [0, 1, 3, 4, 5, 6]] = 1000
    torch.testing.assert_close(alignment.crop_loss(changed, labels, [contract], 8), loss.detach())


def test_sample_mean_not_global_token_mean():
    logits = torch.randn(2, 6, 7, generator=torch.Generator().manual_seed(8), requires_grad=True)
    labels = torch.tensor([[-100, 1, 2, 3, 6, -100], [-100, -100, 4, 5, 6, -100]])
    contracts = [{"input_ids": [1, 2, 3], "crop_indices": [0, 1, 2]},
                 {"input_ids": [4, 5], "crop_indices": [1]}]
    loss = alignment.crop_loss(logits, labels, contracts, 6)
    first = F.cross_entropy(logits[0, :3], torch.tensor([1, 2, 3]))
    second = F.cross_entropy(logits[1, 2:3], torch.tensor([5]))
    torch.testing.assert_close(loss, (first + second) / 2)
    loss.backward()
    assert logits.grad[0].abs().sum() > 0 and logits.grad[1].abs().sum() > 0


@pytest.mark.parametrize("indices", [[], [2], [-1], [0, 0]])
def test_invalid_crop_indices_including_eos_rejected(indices):
    with pytest.raises((ValueError, RuntimeError)):
        alignment.crop_loss(torch.zeros(1, 4, 7), torch.tensor([[-100, 1, 2, 6]]),
                            [{"input_ids": [1, 2], "crop_indices": indices}], 6)


def test_missing_prefix_and_answer_mismatch_rejected():
    for labels in (torch.tensor([[1, 2, 6, -100]]), torch.tensor([[-100, 2, 1, 6]])):
        with pytest.raises((ValueError, RuntimeError)):
            alignment.crop_loss(torch.zeros(1, 4, 7), labels,
                                [{"input_ids": [1, 2], "crop_indices": [0]}], 6)


class VisualStage(nn.Module):
    def __init__(self):
        super().__init__()
        self.bridge = nn.Parameter(torch.tensor(1.))

    def forward(self, image):
        # No access to teacher answers, labels or entity metadata.
        value = image * self.bridge
        return {"predictions": {"pooled_query": value}}


class Routed:
    def __init__(self):
        self.entered = 0

    @contextmanager
    def route(self, stage2, pooled_query, **kwargs):
        self.entered += 1
        yield


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.stage2_model = VisualStage()
        self.language_model = nn.Linear(1, 3, bias=False)
        with torch.no_grad():
            self.language_model.weight.copy_(torch.tensor([[-1.], [1.], [0.]]))
        self.lora = nn.Parameter(torch.tensor(1.))
        self.moe = nn.Parameter(torch.tensor(1.))
        self.tokenizer = SimpleNamespace(eos_token_id=2)
        self.moe_controller = Routed()
        self.calls = []

    def _prepare_visual_prefix(self, predictions):
        self.calls.append("prefix")
        visual = predictions["pooled_query"].reshape(1, 1, 1)
        return visual, torch.ones(1, 1)

    def _language_inputs(self, visual, mask, questions, answers):
        self.calls.append(("language_inputs", answers))
        return visual.expand(1, 3, 1), torch.ones(1, 3), torch.tensor([[-100, 1, 2]])

    def _decoder_visual_summary(self, *args):
        return None

    def _decoder_expert_features(self, *args):
        return None


def test_routed_forward_is_differentiable_and_three_images_change_crop_loss():
    model = ToyModel()
    names = {"bridge": ["stage2_model.bridge"], "lora": ["lora"], "moe": ["moe"]}
    alignment.activate_bridge(model, names, [n for ns in names.values() for n in ns])
    # Wrap actual frozen decoder without changing its weights or the visual graph.
    decoder = model.language_model

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.frozen = decoder

        def forward(self, inputs_embeds, attention_mask, use_cache):
            assert use_cache is False
            return SimpleNamespace(logits=self.frozen(inputs_embeds))

    model.language_model = Decoder()
    model.eval()
    frozen_names = [n for n in model.state_dict() if n != "stage2_model.bridge"]
    frozen_before = alignment.cpu.tensor_fingerprint(model.state_dict(), frozen_names)
    losses = []
    for image in (1., 0., -1.):
        batch = SimpleNamespace(stage2=torch.tensor([image]), questions=("Which crop?",), answers=("crop",))
        audit = {} if image == 1. else None
        loss = alignment.crop_forward(model, batch, [{"input_ids": [1], "crop_indices": [0]}], audit)
        if audit is not None:
            gradient_audit = audit
        assert loss.requires_grad
        losses.append(loss)
    assert losses[0] < losses[1] < losses[2]
    assert model.moe_controller.entered == 3
    losses[0].backward()
    alignment.first_backward_audit(model, names, gradient_audit)
    assert gradient_audit["prefix_gradient_norm"] > 0
    assert gradient_audit["language_gradients_none"] and gradient_audit["moe_gradients_none"]
    assert "_prefix" not in gradient_audit
    assert model.stage2_model.bridge.grad.abs() > 0
    assert all(p.grad is None for n, p in model.named_parameters() if n != "stage2_model.bridge")
    optimizer = torch.optim.AdamW([model.stage2_model.bridge], lr=1e-4)
    before = model.stage2_model.bridge.detach().clone()
    optimizer.step()
    assert not torch.equal(before, model.stage2_model.bridge)
    assert frozen_before == alignment.cpu.tensor_fingerprint(model.state_dict(), frozen_names)
    assert not any(m.training for m in model.modules())


def test_activate_only_existing_bridge_and_freeze_language():
    model = ToyModel()
    names = {"bridge": ["stage2_model.bridge"], "lora": ["lora"], "moe": ["moe"]}
    keys = [n for values in names.values() for n in values]
    active = alignment.activate_bridge(model, names, keys)
    assert active == ["stage2_model.bridge"]
    assert {n for n, p in model.named_parameters() if p.requires_grad} == set(active)
    with pytest.raises((ValueError, RuntimeError)):
        alignment.activate_bridge(model, names, keys + ["language_model.weight"])
    with pytest.raises((ValueError, RuntimeError)):
        alignment.activate_bridge(model, {**names, "bridge": ["language_model.weight"]},
                                  ["language_model.weight", "lora", "moe"])


def gate_inputs():
    before = {"probe_correct": {"crop_accuracy": .375, "free_em": .25}}
    after = {"train_correct": {"crop_accuracy": .75},
             "probe_correct": {"crop_accuracy": .5, "free_em": .25},
             "probe_zero_visual": {"crop_accuracy": .375},
             "probe_wrong_visual": {"crop_accuracy": .375}}
    audit = dict.fromkeys(("finite", "active_changed", "frozen_invariant", "exact_budget"), True)
    return before, after, audit


def test_gate_inclusive_thresholds_diagnostic_only():
    result = alignment.gate(*gate_inputs())
    assert result["passed"] and result["diagnostic_only"] and result["promote"] is False


@pytest.mark.parametrize("field", ["finite", "active_changed", "frozen_invariant", "exact_budget"])
def test_gate_requires_all_integrity_checks(field):
    before, after, audit = gate_inputs()
    audit[field] = False
    assert not alignment.gate(before, after, audit)["passed"]


@pytest.mark.parametrize("change", ["train", "gain", "zero", "wrong", "em"])
def test_gate_rejects_each_metric_failure(change):
    before, after, audit = gate_inputs()
    if change == "train":
        after["train_correct"]["crop_accuracy"] = .749
    elif change == "gain":
        before["probe_correct"]["crop_accuracy"] = .376
    elif change in ("zero", "wrong"):
        after["probe_" + change + "_visual"]["crop_accuracy"] = .376
    else:
        after["probe_correct"]["free_em"] = .249
    assert not alignment.gate(before, after, audit)["passed"]


def test_budget_arithmetic_and_sequential_exposures():
    assert alignment.BUDGET["candidate_teacher_forced_sample_forwards"] == 2 * (64 + 3 * 16) * 8 == 1792
    assert alignment.BUDGET["fresh_generations"] == 2 * 3 * 16 == 96
    assert 64 * 4 * 2 == alignment.BUDGET["training_teacher_forced_sample_forwards"] == 512
    assert alignment.BUDGET["backward_calls"] == 64 * 4 == 256
    assert alignment.BUDGET["max_stage2_sample_forwards"] == 512 + 224 + 96 == 832
    visits = [(u * 8 + m * 2 + j) % 64 for u in range(64) for m in range(4) for j in range(2)]
    assert visits == list(range(64)) * 8


def test_prepare_and_run_refuse_existing_markers_without_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(alignment, "HERE", tmp_path)
    def forbidden(*args):
        raise AssertionError("must refuse before any source/model access")
    monkeypatch.setattr(alignment, "snapshot", forbidden)
    (tmp_path / "prepare.json").write_text("{}")
    with pytest.raises((ValueError, RuntimeError), match="prepare already exists"):
        alignment.prepare({}, tmp_path / "config.json")
    (tmp_path / "run_started.lock").write_text("{}")
    with pytest.raises((ValueError, RuntimeError), match="already attempted"):
        alignment.run({}, tmp_path / "config.json")


def test_disable_language_checkpointing_explicit_and_verified():
    class Language:
        is_gradient_checkpointing = True

        def gradient_checkpointing_disable(self):
            self.is_gradient_checkpointing = False

    model = SimpleNamespace(language_model=Language())
    alignment.disable_language_checkpointing(model)
    assert model.language_model.is_gradient_checkpointing is False
    model.language_model.gradient_checkpointing_disable = lambda: None
    model.language_model.is_gradient_checkpointing = True
    with pytest.raises((ValueError, RuntimeError), match="checkpointing must be disabled"):
        alignment.disable_language_checkpointing(model)


def test_atomic_metadata_only_dynamic_files(tmp_path, monkeypatch):
    monkeypatch.setattr(alignment, "HERE", tmp_path)
    for update in (1, 2):
        alignment.atomic_metadata("pipeline_status.json", {"phase": "TRAIN", "update": update, "mean_loss": .5})
    assert alignment.read(tmp_path / "pipeline_status.json")["update"] == 2
    assert not (tmp_path / "pipeline_status.json.tmp").exists()
    with pytest.raises((ValueError, RuntimeError), match="only dynamic"):
        alignment.atomic_metadata("history.json", [])


def test_summary_reports_target_nll_free_f1_and_per_source():
    rows, generations, metadata = [], [], []
    for i, source in enumerate(alignment.base.science.SOURCES):
        rows.append({"sample_id": str(i), "source": source, "entity": "apple",
                     "candidate_entities": ["apple", "rice"], "whole_nll": [.1, .9],
                     "crop_nll": [.2 + i, 2.], "other_nll": [.3, .4]})
        generations.append({"sample_id": str(i), "prediction": "apple"})
        metadata.append({"sample_id": str(i), "source": source, "answer": "apple"})
    result = alignment.summarize({"probe_correct": rows}, {"probe_correct": generations},
                                 {"metadata": {"probe": metadata}})["probe_correct"]
    assert result["target_crop_nll"] == pytest.approx(.7)
    assert result["free_em"] == result["free_f1"] == 1.
    for i, source in enumerate(alignment.base.science.SOURCES):
        per_source = result["per_source"][source]
        assert per_source["target_crop_nll"] == pytest.approx(.2 + i)
        assert per_source["free_em"] == per_source["free_f1"] == 1.

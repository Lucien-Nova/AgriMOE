import copy
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from scripts import evaluate_w35_visual_dependence as runner


def plan(index=0):
    return {"sample_id": f"sample-{index}", "dataset": "dataset", "task_category": "task",
            "task_id": 1, "answer_mode": "generation", "question": "Public question",
            "options": [], "valid_letters": [], "max_new_tokens": 96,
            "candidates": {variant: [] for variant in runner.VARIANTS}}


def prediction(text="answer", scores=None):
    return {"prediction": text, "candidates": [] if scores is None else ["No", "Yes"],
            "candidate_scores": scores, "decoder_variant": "aligned_native"}


@pytest.mark.parametrize("value", [0, 1, "False", None])
def test_strict_registration_fields_do_not_accept_boolean_coercion(value):
    with pytest.raises(ValueError):
        runner.require_fields({"automatic_promotion": value}, {"automatic_promotion": False},
                              "test")


def test_replay_requires_same_text_candidates_and_tight_scores():
    p = plan()
    p["candidates"]["aligned_native"] = ["No", "Yes"]
    row = prediction("No", [-1.0, -2.0])
    runner.assert_baseline_prediction(row, row, p)
    close = {**row, "candidate_scores": [-1.0 + 9e-7, -2.0]}
    runner.assert_baseline_prediction(close, row, p)
    with pytest.raises(ValueError, match="score drift"):
        runner.assert_baseline_prediction({**row, "candidate_scores": [-1.0 + 2e-6, -2.0]}, row, p)
    with pytest.raises(ValueError):
        runner.assert_baseline_prediction({**row, "prediction": "Yes"}, row, p)
    with pytest.raises(ValueError):
        runner.assert_baseline_prediction({**row, "candidates": ["Yes", "No"]}, row, p)


@pytest.mark.parametrize("scores", [[float("nan"), 0.0], [0.0], [True, 0.0], None])
def test_candidate_schema_refuses_bad_scores(scores):
    p = plan()
    p["candidates"]["aligned_native"] = ["No", "Yes"]
    with pytest.raises(ValueError):
        runner.validate_prediction({**prediction("No", [-1., -2.]), "candidate_scores": scores}, p)


@pytest.mark.parametrize("free,total,accepted", [
    (23999, 46068, False), (24000, 46068, True),
    (47999, 100000, False), (48000, 100000, True),
])
def test_gpu_guard_checks_fixed_floor_and_allocator_headroom(
        tmp_path, monkeypatch, free, total, accepted):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    config = {"logdir": "logs", "gpu_lock": "logs/run.lock", "gpu_uuid": "registered-gpu",
              "minimum_free_mib_at_launch": 24000, "cuda_memory_fraction": .45}

    def query(command, **kwargs):
        assert command[:3] == ["nvidia-smi", "-i", "registered-gpu"]
        assert "memory.total" in command[3]
        return SimpleNamespace(stdout=f"registered-gpu, {free}, {total}\n")

    monkeypatch.setattr(runner.subprocess, "run", query)
    if accepted:
        with runner.gpu_guard(config) as resource:
            assert resource["free_mib"] == free
            assert resource["required_free_mib"] == max(24000, int(total * .45) + 3000)
            with pytest.raises(BlockingIOError):
                with runner.gpu_guard(config):
                    raise AssertionError("Concurrent same-job launch was allowed")
    else:
        with pytest.raises(RuntimeError, match="launch requirement"):
            with runner.gpu_guard(config):
                raise AssertionError("Insufficient resource launch was allowed")


@pytest.mark.parametrize("drift", [False, True])
def test_reference_only_after_both_predictions_and_replay(tmp_path, monkeypatch, drift):
    calls, reference_reads = Counter(), []

    class Sample:
        def __init__(self, index):
            self.index = index

        @property
        def answer(self):
            assert calls[self.index] == 2
            reference_reads.append(self.index)
            return f"reference-{self.index}"

    class Batch:
        def __init__(self, index, condition):
            self.index, self.condition = index, condition

        def to(self, device):
            assert device == torch.device("cpu")
            return self

    def matched(sample, collator):
        return Batch(sample.index, "matched")

    def altered(sample, donor, collator, **kwargs):
        return Batch(sample.index, "train_fit_visual_replacement")

    def predict(model, batch, public, **kwargs):
        assert "reference" not in public
        calls[batch.index] += 1
        text = f"answer-{batch.index}"
        if batch.condition != "matched":
            text = "altered-" + text
        if drift and batch.condition == "matched":
            text = "drift"
        return prediction(text), {"generation_calls": 1, "candidate_score_calls": 0}

    def paired(left, right):
        assert len(left) == len(right) == 332
        assert all("reference" not in row for row in left + right)
        return {"sample_count": 332}

    def metrics(rows):
        assert len(rows) == 332
        assert all(row["reference"] == f"reference-{i}" for i, row in enumerate(rows))
        return {"sample_count": 332}

    monkeypatch.setattr(runner, "blind_monitor_batch", matched)
    visual = SimpleNamespace(visual_intervention_batch=altered,
                             assert_visual_only_change=lambda left, right: None,
                             predict_aligned_native=predict, paired_visual_summary=paired)
    model = torch.nn.Linear(1, 1).requires_grad_(False).eval()
    prepared = {
        "records": [{"sample": Sample(i)} for i in range(332)],
        "plans": [plan(i) for i in range(332)],
        "donor_plan": [{"donor_sample_id": f"donor-{i}", "target_group_id": f"t-{i}",
                        "donor_group_id": f"d-{i}"} for i in range(332)],
        "donor_by_id": {f"donor-{i}": {"sample": Sample(i + 332)} for i in range(332)},
        "collator": None,
        "baselines": {"parent": [prediction(f"answer-{i}") for i in range(332)]},
    }
    public_copy = copy.deepcopy(prepared["plans"])
    args = (model, "parent", prepared, tmp_path, torch.device("cpu"), torch, visual,
            SimpleNamespace(grouped_metrics=metrics), lambda *args, **kwargs: None)
    if drift:
        with pytest.raises(ValueError, match="Matched baseline drift"):
            runner.predict_case(*args)
        assert calls == {0: 2}
        assert not reference_reads
        assert not list(tmp_path.glob("*.jsonl"))
    else:
        result = runner.predict_case(*args)
        assert reference_reads == list(range(332))
        assert calls == dict.fromkeys(range(332), 2)
        assert result["parameters_unchanged"] and result["buffers_unchanged"]
        assert result["matched_baseline_replayed_exactly"]
        assert result["forward_calls"] == {
            condition: {"generation_calls": 332, "candidate_score_calls": 0}
            for condition in runner.CONDITIONS}
        assert len(list(tmp_path.glob("*.jsonl"))) == 2
    assert prepared["plans"] == public_copy

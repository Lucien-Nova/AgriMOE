from dataclasses import dataclass
import math

import pytest
import torch

from scripts import diagnose_agrimoe_crop_signal_v1 as runner


def test_crop_losses_are_causal_and_exclude_template_and_eos():
    labels = torch.tensor([[-100, -100, 1, 2, 3, 4]])
    logits = torch.zeros(1, 6, 5)
    logits[0, 2, 2] = 4.  # predicts the label at3: the crop, not the template
    contract = {"input_ids": [1, 2, 3], "crop_indices": [1]}
    result = runner.token_losses(logits, labels, [contract], 4)[0]
    assert result["crop_nll"] < .1
    assert result["other_nll"] == pytest.approx(math.log(5))
    assert result["whole_nll"] == pytest.approx((result["crop_nll"] + 3 * math.log(5)) / 4)
    assert result["token_ids"] == [1, 2, 3, 4]


def test_ignored_prefix_and_right_padding_are_not_supervision():
    logits = torch.zeros(2, 7, 5)
    labels = torch.tensor([[-100, -100, 1, 2, 3, 4, -100], [-100, 1, 2, 3, 4, -100, -100]])
    contracts = [{"input_ids": [1, 2, 3], "crop_indices": [1]}] * 2
    result = runner.token_losses(logits, labels, contracts, 4)
    assert len(result) == 2
    assert all(len(r["token_nll"]) == 4 for r in result)
    assert result[0]["crop_nll"] == pytest.approx(result[1]["crop_nll"])


@pytest.mark.parametrize("labels", [[-100, 1, 2, 2], [-100, 1, 2, 3]])
def test_packed_answer_or_eos_mismatch_stops(labels):
    with pytest.raises(Exception, match="packed answer"):
        runner.token_losses(torch.zeros(1, 4, 5), torch.tensor([labels]),
                            [{"input_ids": [1, 2], "crop_indices": [1]}], 4)


def test_missing_causal_prefix_fails():
    with pytest.raises(Exception, match="causal prefix"):
        runner.token_losses(torch.zeros(1, 3, 5), torch.tensor([[1, 2, 4]]),
                            [{"input_ids": [1, 2], "crop_indices": [1]}], 4)


def test_nonfinite_token_loss_fails():
    logits = torch.full((1, 4, 5), float("nan"))
    with pytest.raises(Exception, match="nonfinite"):
        runner.token_losses(logits, torch.tensor([[-100, 1, 2, 4]]),
                            [{"input_ids": [1, 2], "crop_indices": [1]}], 4)


def test_blind_happens_before_sanitize(monkeypatch):
    @dataclass
    class Sample:
        answer: str
    observed = []
    def sanitize(sample, *, format_question):
        observed.append(sample.answer)
        return sample
    monkeypatch.setattr(runner, "sanitize_sample", sanitize)
    original = Sample("rice")
    assert runner.blind([original])[0].answer == "__INFERENCE_ONLY__"
    assert observed == ["__INFERENCE_ONLY__"] and original.answer == "rice"


def test_budget_has_no_training_and_counts_actual_sample_forwards():
    b = runner.BUDGET
    assert b["optimizer_updates"] == b["backward_calls"] == 0
    assert b["feature_next_token_sample_forwards"] == 2 * (64 + 16 * 3)
    assert b["candidate_teacher_forced_sample_forwards"] == 2 * 16 * 3 * 8
    assert b["fresh_generations"] == 2 * 16 * 3
    assert b["stage2_sample_forwards"] == 2 * (64 + 16 * 3) + 2 * 16 * 3 * 2

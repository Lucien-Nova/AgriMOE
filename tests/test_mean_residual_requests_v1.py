from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts import agrimoe_mean_residual_metrics_v1 as metrics
from scripts import audit_agrimoe_mean_residual_v1 as independent
from scripts import train_agrimoe_mean_residual_v1 as runner


class Stage(nn.Module):
    def forward(self, batch):
        return None


class BaseLM(nn.Module):
    def forward(self, **kwargs):
        return None

    def generate(self):
        for _ in range(3):
            self(input_ids=torch.ones(1, 2, dtype=torch.long), use_cache=True)


class PeftLike(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = BaseLM()

    def forward(self, **kwargs):
        return self.base(**kwargs)

    def get_base_model(self):
        return self.base

    def generate(self):
        return self.base.generate()


def model():
    return SimpleNamespace(
        stage2_model=Stage(), language_model=PeftLike(), _suppress_visual_prefix=False
    )


def test_teacher_and_generation_count_underlying_not_peft_forward():
    m = model()
    with runner.Requests(m) as counter, torch.no_grad():
        counter.begin("teacher", "control", "correct", 0)
        m.stage2_model(SimpleNamespace(task_ids=torch.ones(1, dtype=torch.long)))
        m.language_model(
            inputs_embeds=torch.ones(1, 2, 3), attention_mask=torch.ones(1, 2), use_cache=False
        )
        counter.end()
        counter.begin("gen", "control", "correct", 0)
        m.stage2_model(SimpleNamespace(task_ids=torch.ones(1, dtype=torch.long)))
        m.language_model.generate()
        counter.end()
    assert counter.records[0]["lm"] == 1 and counter.records[1]["lm"] == 3
    assert not m.language_model.base._forward_pre_hooks


@pytest.mark.parametrize("fault", ["extra_teacher", "gradient", "prefix", "batch", "gen_cap"])
def test_request_refusals_before_excess_forward(fault):
    m = model()
    with runner.Requests(m) as counter, torch.no_grad():
        with pytest.raises(ValueError):
            counter.begin("gen" if fault == "gen_cap" else "teacher", "control", "correct", 0)
            if fault == "prefix":
                m._suppress_visual_prefix = True
            if fault == "gradient":
                with torch.enable_grad():
                    m.stage2_model(SimpleNamespace(task_ids=torch.ones(1, dtype=torch.long)))
            else:
                m.stage2_model(
                    SimpleNamespace(
                        task_ids=torch.ones(2 if fault == "batch" else 1, dtype=torch.long)
                    )
                )
                for _ in range(97 if fault == "gen_cap" else 2):
                    m.language_model(inputs_embeds=torch.ones(1, 2, 3), use_cache=False)
    assert not m.stage2_model._forward_pre_hooks


def predictions():
    references = [
        {"sample_id": str(i), "source": "cddm" if i < 8 else "plantexpertvqa", "reference": "apple"}
        for i in range(16)
    ]
    groups = {
        name: [
            {
                "sample_id": str(i),
                "prediction": "apple" if name == "candidate_correct" else "orange",
            }
            for i in range(16)
        ]
        for name in (
            "parent_correct",
            "control_correct",
            "control_zero_visual",
            "control_wrong_visual",
            "candidate_correct",
            "candidate_zero_visual",
            "candidate_wrong_visual",
        )
    }
    return groups, references


def test_metrics_match_independent_and_do_not_promote():
    raw, refs = predictions()
    a = metrics.summarize(raw, refs)
    b = independent.score(raw, refs)
    from scripts.audit_agrimoe_prefix_ablation_v1 import _compare

    _compare(a, b)
    assert a["pilot_gate"]["passed"] is True
    assert a["promote"] is False and a["independent_confirmation"] is False
    assert len(independent.expected_requests()) == 378


def test_no_image_advantage_or_source_regression_cannot_pass():
    raw, refs = predictions()
    raw["candidate_zero_visual"] = raw["candidate_correct"]
    assert not metrics.summarize(raw, refs)["pilot_gate"]["passed"]
    raw["candidate_correct"][0]["sample_id"] = "wrong"
    with pytest.raises(ValueError):
        metrics.summarize(raw, refs)


def test_raw_predictions_may_not_contain_references():
    raw, refs = predictions()
    raw["candidate_correct"][0]["reference"] = "apple"
    with pytest.raises(ValueError):
        metrics.summarize(raw, refs)

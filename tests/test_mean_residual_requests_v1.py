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
        return self.base.forward(**kwargs)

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


def test_real_tiny_peft_teacher_and_generation_cpu():
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM

    base = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=16,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
            bos_token_id=2,
            eos_token_id=1,
            pad_token_id=0,
        )
    )
    language = get_peft_model(
        base,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"]
        ),
    )
    language.eval()
    m = SimpleNamespace(
        stage2_model=Stage(), language_model=language, _suppress_visual_prefix=False
    )
    inputs = language.get_input_embeddings()(torch.tensor([[2, 3, 4]]))
    with runner.Requests(m) as counter, torch.no_grad():
        counter.begin("teacher", "control", "correct", 0)
        m.stage2_model(SimpleNamespace(task_ids=torch.ones(1, dtype=torch.long)))
        language(
            inputs_embeds=inputs, attention_mask=torch.ones(1, 3, dtype=torch.long), use_cache=False
        )
        counter.end()
        counter.begin("gen", "control", "correct", 0)
        m.stage2_model(SimpleNamespace(task_ids=torch.ones(1, dtype=torch.long)))
        language.generate(
            inputs_embeds=inputs,
            attention_mask=torch.ones(1, 3, dtype=torch.long),
            max_new_tokens=3,
            min_new_tokens=2,
            do_sample=False,
            pad_token_id=0,
            eos_token_id=1,
        )
        counter.end()
    assert counter.records[0]["lm"] == 1 and 2 <= counter.records[1]["lm"] <= 3
    assert not language._forward_pre_hooks and not language.get_base_model()._forward_pre_hooks


def test_failed_request_preserves_partial_counters_without_raw_inputs(tmp_path):
    m = model()
    path = tmp_path / "partial.json"
    with pytest.raises(ValueError, match="Incomplete request"):
        with runner.Requests(m, path) as counter, torch.no_grad():
            counter.begin("teacher", "control", "correct", 0)
            m.stage2_model(SimpleNamespace(task_ids=torch.ones(1, dtype=torch.long)))
            counter.end()
    import json

    partial = json.loads(path.read_text())
    assert partial["active_request"]["stage2"] == 1 and partial["active_request"]["lm"] == 0
    assert partial["valid_performance_metrics"] is False
    assert not m.language_model._forward_pre_hooks
    assert not m.language_model.base._forward_pre_hooks


def test_nested_outer_and_base_call_is_not_double_counted():
    class Nested(PeftLike):
        def forward(self, **kwargs):
            return self.base(**kwargs)

    m = SimpleNamespace(
        stage2_model=Stage(), language_model=Nested(), _suppress_visual_prefix=False
    )
    with runner.Requests(m) as counter, torch.no_grad():
        counter.begin("teacher", "control", "correct", 0)
        m.stage2_model(SimpleNamespace(task_ids=torch.ones(1, dtype=torch.long)))
        m.language_model(inputs_embeds=torch.ones(1, 2, 3), use_cache=False)
        counter.end()
        assert counter.outer_depth == 0
    assert counter.records[0]["lm"] == 1
    assert not m.language_model._forward_hooks


def test_outer_depth_and_hooks_cleanup_when_forward_raises():
    class Broken(PeftLike):
        def forward(self, **kwargs):
            raise RuntimeError("synthetic LM error")

    m = SimpleNamespace(
        stage2_model=Stage(), language_model=Broken(), _suppress_visual_prefix=False
    )
    counter = runner.Requests(m)
    with pytest.raises(RuntimeError, match="synthetic LM error"):
        with counter, torch.no_grad():
            counter.begin("teacher", "control", "correct", 0)
            m.stage2_model(SimpleNamespace(task_ids=torch.ones(1, dtype=torch.long)))
            m.language_model(inputs_embeds=torch.ones(1, 2, 3), use_cache=False)
    assert counter.outer_depth == 0
    assert not m.language_model._forward_hooks and not m.language_model._forward_pre_hooks
    assert not m.language_model.base._forward_pre_hooks

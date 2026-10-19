from types import SimpleNamespace

import pytest
import torch
from torch import nn

from agrimoe.models.language.qwen_bridge import QwenVisionLanguageBridge
from agrimoe.models.language.qwen_candidate_padding_v1 import (
    install_candidate_padding_fix, right_pad_candidate_inputs,
)
from scripts.agrimoe_development_repair import install_generation_repair


class Tokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def __len__(self): return 8
    def convert_ids_to_tokens(self, ids): return [str(i) for i in ids]
    def encode(self, answer, **kwargs): return {"A": [1], "B": [2], "many": [1, 2]}[answer]
    def apply_chat_template(self, messages, **kwargs):
        return [3, 4] if messages[-1]["content"] == "short" else [3, 5, 6, 4]


class Stage2(nn.Module):
    def forward(self, batch):
        n = batch.shape[0]
        return {"predictions": {"projected_queries": torch.tensor([[[-1., 1.]]]).expand(n, 1, 2),
                                "query_mask": torch.ones(n, 1, dtype=torch.bool),
                                "pooled_query": -torch.ones(n, 2)}}


class Language(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=2)
        self.embedding = nn.Embedding(8, 2)
        with torch.no_grad():
            self.embedding.weight.zero_()
            self.embedding.weight[4, 0] = 3

    def get_input_embeddings(self): return self.embedding
    def forward(self, *, inputs_embeds, **kwargs):
        logits = inputs_embeds.new_zeros((*inputs_embeds.shape[:2], 8))
        logits[..., 1] = inputs_embeds[..., 0]
        logits[..., 2] = -inputs_embeds[..., 0]
        return SimpleNamespace(logits=logits)


def model():
    bridge = QwenVisionLanguageBridge(Stage2(), Language(), Tokenizer(), 2)
    with torch.no_grad():
        bridge.visual_to_language[1].weight.copy_(torch.eye(2))
        bridge.visual_to_language[1].bias.zero_()
    return bridge


def batch(questions):
    return SimpleNamespace(questions=questions, stage2=torch.zeros(len(questions), 1))


def test_actual_packer_and_scorer_wrong_after_left_padding_then_fixed():
    bridge = model()
    inputs = batch(("short", "long"))
    candidates = (("A", "B"), ("A", "B"))
    expected = bridge.score_candidate_first_tokens(inputs, candidates)
    assert expected[0][0] > expected[0][1]
    install_generation_repair(bridge)
    bad = bridge.score_candidate_first_tokens(inputs, candidates)
    assert bad[0][0] < bad[0][1]
    original_packer = bridge._language_inputs
    before = {k: v.clone() for k, v in bridge.state_dict().items()}
    install_candidate_padding_fix(bridge)
    actual = bridge.score_candidate_first_tokens(inputs, candidates)
    assert actual == expected
    for index, question in enumerate(inputs.questions):
        single = bridge.score_candidate_first_tokens(batch((question,)), (candidates[index],))
        assert actual[index] == single[0]
    assert bridge._language_inputs is original_packer
    visual = torch.zeros(2, 1, 2)
    _, mask, _ = bridge._language_inputs(visual, torch.ones(2, 1, dtype=torch.bool), inputs.questions, None)
    assert mask[:, -1].eq(1).all()
    assert mask[0, 0] == 0
    assert before.keys() == bridge.state_dict().keys()
    for key, value in bridge.state_dict().items(): assert torch.equal(value, before[key])


def test_exception_restores_generation_adapter_and_install_is_idempotent(monkeypatch):
    bridge = model()
    install_generation_repair(bridge)
    install_candidate_padding_fix(bridge)
    original = bridge._language_inputs
    scorer = bridge.score_candidate_first_tokens
    assert install_candidate_padding_fix(bridge) is bridge
    assert bridge.score_candidate_first_tokens is scorer
    with pytest.raises(ValueError, match="exactly one token"):
        bridge.score_candidate_first_tokens(batch(("short",)), (("many",),))
    assert bridge._language_inputs is original
    assert bridge._candidate_padding_v1_active is False
    def fail(**kwargs): raise RuntimeError("injected decoder failure")
    with monkeypatch.context() as patch:
        patch.setattr(bridge.language_model, "forward", fail)
        with pytest.raises(RuntimeError, match="injected"):
            bridge.score_candidate_first_tokens(batch(("short",)), (("A", "B"),))
    assert bridge._language_inputs is original
    assert bridge.score_candidate_first_tokens(batch(("short",)), (("A", "B"),))[0][0] > -1


@pytest.mark.parametrize("mask", [torch.zeros(1, 2), torch.tensor([[1., .5]])])
def test_invalid_masks_rejected(mask):
    with pytest.raises(ValueError): right_pad_candidate_inputs(torch.zeros(1, 2, 2), mask)


def test_real_tiny_qwen_candidate_scores_match_single_sample():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(41)
    lm = Qwen2ForCausalLM(Qwen2Config(vocab_size=8, hidden_size=8, intermediate_size=16,
                                    num_hidden_layers=1, num_attention_heads=2,
                                    num_key_value_heads=2, attention_dropout=0.,
                                    eos_token_id=2, pad_token_id=0))
    bridge = QwenVisionLanguageBridge(Stage2(), lm, Tokenizer(), 2)
    bridge.eval()
    inputs = batch(("short", "long"))
    candidates = (("A", "B"), ("A", "B"))
    with torch.no_grad():
        expected = bridge.score_candidate_first_tokens(inputs, candidates)
        install_generation_repair(bridge)
        install_candidate_padding_fix(bridge)
        actual = bridge.score_candidate_first_tokens(inputs, candidates)
        assert torch.allclose(torch.tensor(actual), torch.tensor(expected), atol=1e-6)
        for i, question in enumerate(inputs.questions):
            single = bridge.score_candidate_first_tokens(batch((question,)), (candidates[i],))
            assert torch.allclose(torch.tensor(actual[i]), torch.tensor(single[0]), atol=1e-6)

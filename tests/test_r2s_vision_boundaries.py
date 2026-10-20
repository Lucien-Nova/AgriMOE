import torch
from torch import nn

from agrimoe.models.language.qwen_bridge import QwenVisionLanguageBridge


class BoundaryTokenizer:
    token_ids = {
        "<|vision_start|>": 10,
        "<|image_pad|>": 11,
        "<|vision_end|>": 12,
    }

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.token_ids[token]

    def apply_chat_template(
        self, messages: list[dict[str, str]], *, tokenize: bool, add_generation_prompt: bool
    ) -> list[int]:
        assert tokenize and add_generation_prompt
        content = messages[1]["content"]
        if "<|image_pad|>" in content:
            return [1, 2, 10, 11, 12, 3, 4]
        return [1, 2, 3, 4]

    def encode(self, text: str, **_: object) -> list[int]:
        assert text
        return [7]


class TinyLanguageModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(32, 5)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embedding


def bridge_with_boundary_flag(enabled: bool) -> QwenVisionLanguageBridge:
    bridge = object.__new__(QwenVisionLanguageBridge)
    nn.Module.__init__(bridge)
    bridge.language_model = TinyLanguageModel()
    bridge.tokenizer = BoundaryTokenizer()
    bridge.use_vision_boundaries = enabled
    bridge.max_sequence_tokens = 1024
    return bridge


def test_native_vision_boundaries_replace_image_pad_inside_user_prompt() -> None:
    bridge = bridge_with_boundary_flag(True)
    visual = torch.full((1, 2, 5), 99.0)
    inputs, mask, labels = bridge._language_inputs(
        visual,
        torch.ones(1, 2, dtype=torch.bool),
        ("question",),
        None,
    )
    embedding = bridge.language_model.get_input_embeddings()
    assert labels is None
    assert mask.sum().item() == 8
    assert torch.equal(inputs[0, :3], embedding(torch.tensor([1, 2, 10])))
    assert torch.equal(inputs[0, 3:5], visual[0])
    assert torch.equal(inputs[0, 5:8], embedding(torch.tensor([12, 3, 4])))


def test_parent_prefix_layout_is_unchanged_without_boundary_flag() -> None:
    bridge = bridge_with_boundary_flag(False)
    visual = torch.full((1, 2, 5), 99.0)
    inputs, mask, _ = bridge._language_inputs(
        visual,
        torch.ones(1, 2, dtype=torch.bool),
        ("question",),
        None,
    )
    assert mask.sum().item() == 6
    assert torch.equal(inputs[0, :2], visual[0])


def test_true_text_only_control_removes_every_visual_prefix_token() -> None:
    bridge = object.__new__(QwenVisionLanguageBridge)
    nn.Module.__init__(bridge)
    bridge.visual_to_language = nn.Identity()
    bridge.predicted_concept_residual = None
    bridge.predicted_concept_prefix = None
    bridge._suppress_visual_prefix = False
    predictions = {
        "projected_queries": torch.randn(2, 4, 5),
        "query_mask": torch.ones(2, 4, dtype=torch.bool),
    }

    original_queries, original_mask = bridge._prepare_visual_prefix(predictions)
    with bridge.without_visual_prefix():
        text_only_queries, text_only_mask = bridge._prepare_visual_prefix(predictions)
    restored_queries, restored_mask = bridge._prepare_visual_prefix(predictions)

    assert original_queries.shape == (2, 4, 5)
    assert original_mask.shape == (2, 4)
    assert text_only_queries.shape == (2, 0, 5)
    assert text_only_mask.shape == (2, 0)
    assert torch.equal(restored_queries, original_queries)
    assert torch.equal(restored_mask, original_mask)


def test_zero_query_embeddings_are_not_a_true_text_only_control() -> None:
    bridge = object.__new__(QwenVisionLanguageBridge)
    nn.Module.__init__(bridge)
    bridge.visual_to_language = nn.Linear(4, 5)
    with torch.no_grad():
        bridge.visual_to_language.weight.zero_()
        bridge.visual_to_language.bias.fill_(2.0)
    bridge.predicted_concept_residual = None
    bridge.predicted_concept_prefix = None
    bridge._suppress_visual_prefix = False
    predictions = {
        "projected_queries": torch.zeros(1, 2, 4),
        "query_mask": torch.ones(1, 2, dtype=torch.bool),
    }

    queries, mask = bridge._prepare_visual_prefix(predictions)
    assert torch.equal(queries, torch.full((1, 2, 5), 2.0))
    assert mask.all()
    with bridge.without_visual_prefix():
        queries, mask = bridge._prepare_visual_prefix(predictions)
    assert queries.shape == (1, 0, 5)
    assert mask.shape == (1, 0)


def test_text_only_context_restores_nested_state_after_exception() -> None:
    bridge = object.__new__(QwenVisionLanguageBridge)
    nn.Module.__init__(bridge)
    bridge._suppress_visual_prefix = False
    try:
        with bridge.without_visual_prefix():
            assert bridge._suppress_visual_prefix is True
            with bridge.without_visual_prefix():
                assert bridge._suppress_visual_prefix is True
            assert bridge._suppress_visual_prefix is True
            raise RuntimeError("synthetic evaluation failure")
    except RuntimeError as error:
        assert str(error) == "synthetic evaluation failure"
    else:
        raise AssertionError("synthetic failure was not raised")
    assert bridge._suppress_visual_prefix is False

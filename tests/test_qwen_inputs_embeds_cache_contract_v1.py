"""Synthetic CPU contract checks, without pretrained weights or research assets."""

from __future__ import annotations

import pytest
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM


@pytest.mark.parametrize("masked_prefix", [False, True])
def test_peft_embedded_prefix_cached_logits_match_full_recompute(masked_prefix):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(731)
        base = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                max_position_embeddings=64,
                bos_token_id=2,
                eos_token_id=None,
                pad_token_id=0,
                use_cache=False,
                attn_implementation="eager",
            )
        )
        language = get_peft_model(
            base,
            LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=2,
                lora_alpha=4,
                target_modules=["q_proj", "v_proj"],
            ),
        ).eval()
        # Exercise an active adapter, not only PEFT's default zero-output adapter.
        with torch.no_grad():
            for name, parameter in language.named_parameters():
                if "lora_B" in name:
                    parameter.normal_(std=0.05)
        prompt = language.get_input_embeddings()(torch.tensor([[2, 7, 9]]))
        prefix = torch.randn(1, 3, 16)
        inputs = torch.cat((prefix, prompt), dim=1)
        mask = torch.ones(1, 6, dtype=torch.long)
        if masked_prefix:
            mask[:, 1] = 0

        def compare(embeddings):
            calls = []

            def observe(module, args, kwargs):
                embedded = kwargs.get("inputs_embeds")
                ids = kwargs.get("input_ids")
                calls.append(
                    (
                        None if embedded is None else tuple(embedded.shape),
                        None if ids is None else tuple(ids.shape),
                        kwargs.get("use_cache"),
                    )
                )

            hook = base.register_forward_pre_hook(observe, with_kwargs=True)
            try:
                with torch.no_grad():
                    generated = language.generate(
                        inputs_embeds=embeddings,
                        attention_mask=mask,
                        max_new_tokens=3,
                        min_new_tokens=2,
                        do_sample=False,
                        pad_token_id=0,
                        eos_token_id=None,
                        return_dict_in_generate=True,
                        output_logits=True,
                    )
            finally:
                hook.remove()
            assert generated.sequences.shape == (1, 3)
            assert len(generated.logits) == len(calls) == 3
            assert calls[0] == ((1, 6, 16), None, True)
            assert calls[1:] == [(None, (1, 1), True)] * 2
            for step, cached_logits in enumerate(generated.logits):
                tokens = generated.sequences[:, :step]
                full = torch.cat((embeddings, language.get_input_embeddings()(tokens)), dim=1)
                full_mask = torch.cat((mask, torch.ones_like(tokens)), dim=1)
                positions = full_mask.cumsum(-1) - 1
                positions.masked_fill_(full_mask == 0, 1)
                with torch.no_grad():
                    reference = (
                        language(
                            inputs_embeds=full,
                            attention_mask=full_mask,
                            position_ids=positions,
                            use_cache=False,
                        )
                        .logits[:, -1]
                        .float()
                    )
                torch.testing.assert_close(cached_logits, reference, rtol=1e-4, atol=1e-6)
                assert torch.equal(cached_logits.argmax(-1), generated.sequences[:, step])
            return generated.logits

        original = compare(inputs)
        changed = inputs.clone()
        changed[:, 0] = -inputs[:, 0]
        perturbed = compare(changed)
        # Logits can respond to an image-like prefix even with identical greedy tokens.
        for first, second in zip(original, perturbed):
            assert (first - second).abs().max().item() > 1e-6
        if masked_prefix:
            hidden = inputs.clone()
            hidden[:, 1] = 100 * torch.randn_like(hidden[:, 1])
            ignored = compare(hidden)
            for first, second in zip(original, ignored):
                torch.testing.assert_close(first, second, rtol=1e-4, atol=1e-6)
        assert base.config.use_cache is False


@pytest.mark.parametrize("residual_enabled", [False, True])
def test_actual_bridge_training_prefix_matches_generation_prefill(residual_enabled):
    from types import SimpleNamespace

    from torch import nn

    from agrimoe.models.language.cached_visual_prefix_residual_v1 import (
        install_cached_visual_prefix_residual,
    )
    from agrimoe.models.language.qwen_bridge import QwenVisionLanguageBridge
    from scripts.agrimoe_development_repair import install_generation_repair

    class SyntheticTokenizer:
        eos_token_id = 1
        pad_token_id = 0

        def __len__(self):
            return 32

        def convert_ids_to_tokens(self, ids):
            return ["." if i < 2 else f"word{i}" for i in ids]

        def apply_chat_template(self, messages, **kwargs):
            assert messages[-1]["content"] == "synthetic question"
            assert kwargs == {"tokenize": True, "add_generation_prompt": True}
            return [2, 3, 4]

        def encode(self, answer, **kwargs):
            assert answer == "synthetic answer"
            assert kwargs["add_special_tokens"] is False
            return [7, 8]

        def batch_decode(self, ids, **kwargs):
            assert kwargs == {"skip_special_tokens": True}
            self.generated = ids.detach().clone()
            return ["synthetic decoded output"]

    class SyntheticStage(nn.Module):
        def forward(self, batch):
            return {
                "predictions": {
                    "projected_queries": batch.queries,
                    "query_mask": torch.tensor([[True, False, True]]),
                },
                "losses": {"total": batch.queries.sum() * 0},
            }

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(732)
        base = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                max_position_embeddings=64,
                eos_token_id=1,
                pad_token_id=0,
                use_cache=False,
            )
        )
        language = get_peft_model(
            base,
            LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=2,
                lora_alpha=4,
                target_modules=["q_proj", "v_proj"],
            ),
        )
        tokenizer = SyntheticTokenizer()
        bridge = QwenVisionLanguageBridge(
            SyntheticStage(),
            language,
            tokenizer,
            4,
            auxiliary_weight=0,
            max_answer_tokens=8,
            max_sequence_tokens=64,
        ).eval()
        install_generation_repair(bridge)
        if residual_enabled:
            install_cached_visual_prefix_residual(bridge, 256)
            with torch.no_grad():
                bridge.cached_visual_prefix_residual.projection.weight.normal_(std=0.01)
        batch = SimpleNamespace(
            stage2=SimpleNamespace(
                queries=torch.randn(1, 3, 4),
                visual_tokens=torch.randn(1, 2, 256),
                visual_mask=torch.ones(1, 2, dtype=torch.bool),
            ),
            questions=("synthetic question",),
            answers=("synthetic answer",),
        )
        teacher, generation = {}, []

        def teacher_pre(module, args, kwargs):
            teacher.update(
                {
                    name: kwargs[name].detach().clone()
                    for name in ("inputs_embeds", "attention_mask", "labels")
                }
            )

        def teacher_post(module, args, output):
            teacher["logits"] = output.logits.detach().clone()

        handles = [
            language.register_forward_pre_hook(teacher_pre, with_kwargs=True),
            language.register_forward_hook(teacher_post),
        ]
        try:
            with torch.no_grad():
                output = bridge(batch)
        finally:
            for handle in handles:
                handle.remove()
        assert torch.isfinite(output["loss"])

        def generation_pre(module, args, kwargs):
            if kwargs.get("inputs_embeds") is not None:
                generation.append(
                    {
                        name: kwargs[name].detach().clone()
                        for name in ("inputs_embeds", "attention_mask")
                    }
                )

        def generation_post(module, args, output):
            if "logits" not in generation[0]:
                generation[0]["logits"] = output.logits[:, -1].detach().clone()

        handles = [
            base.register_forward_pre_hook(generation_pre, with_kwargs=True),
            base.register_forward_hook(generation_post),
        ]
        try:
            bridge.generate(batch, max_new_tokens=3, min_new_tokens=2)
        finally:
            for handle in handles:
                handle.remove()
        assert len(generation) == 1
        prefill = generation[0]
        # Two valid visual slots and three prompt tokens; no masked visual slot.
        assert prefill["inputs_embeds"].shape == (1, 5, 16)
        assert torch.equal(teacher["inputs_embeds"][:, :5], prefill["inputs_embeds"])
        assert torch.equal(teacher["attention_mask"][:, :5], prefill["attention_mask"])
        assert teacher["labels"].tolist() == [[-100] * 5 + [7, 8, 1]]
        torch.testing.assert_close(
            teacher["logits"][:, 4],
            prefill["logits"],
            rtol=1e-4,
            atol=1e-6,
        )
        constrained = prefill["logits"].clone()
        constrained[:, :2] = -torch.inf
        assert torch.equal(constrained.argmax(-1), tokenizer.generated[:, 0])
        assert not base._forward_hooks and not base._forward_pre_hooks

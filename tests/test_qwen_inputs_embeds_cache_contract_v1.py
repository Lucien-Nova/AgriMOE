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

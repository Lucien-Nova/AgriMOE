"""Synthetic CPU gradient checks, not a trained-model visual-dependence result."""
from types import SimpleNamespace

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from agrimoe.models.fusion.projector_masked_v1 import install_mask_safe_projector
from agrimoe.models.language.qwen_bridge import QwenVisionLanguageBridge
from agrimoe.models.query_former import DynamicQueryConfig, Stage2QueryModel, Stage2TrainingModel


class Tokenizer:
    eos_token_id = 2
    pad_token_id = 0
    def __len__(self): return 16
    def convert_ids_to_tokens(self, ids): return [str(i) for i in ids]
    def apply_chat_template(self, messages, **kwargs): return [3, 4, 5]
    def encode(self, answer, **kwargs): return [6] if answer == "A" else [7]


def test_real_stage2_to_qwen_language_gradient_and_masked_padding():
    torch.manual_seed(51)
    query = Stage2QueryModel(visual_dim=4, hidden_dim=8, output_dim=8, num_tasks=2,
                            concept_vocabulary_size=3, text_embedding_dim=8,
                            query_config=DynamicQueryConfig(base_queries=2, task_queries=0,
                                concept_queries=0, text_queries=0,
                                use_task=False, use_concept=False, use_text=False),
                            num_layers=1, num_heads=2)
    install_mask_safe_projector(query.visual_projector)
    lm = Qwen2ForCausalLM(Qwen2Config(vocab_size=16, hidden_size=8, intermediate_size=16,
                                    num_hidden_layers=1, num_attention_heads=2,
                                    num_key_value_heads=2, attention_dropout=0.,
                                    eos_token_id=2, pad_token_id=0))
    bridge = QwenVisionLanguageBridge(Stage2TrainingModel(query), lm, Tokenizer(), 8,
                                     auxiliary_weight=0.)
    bridge.eval()
    tokens = torch.randn(2, 3, 4)
    tokens[:, 2] = float("nan")
    tokens.requires_grad_()
    stage2 = SimpleNamespace(visual_tokens=tokens,
                            visual_mask=torch.tensor([[True, True, False]] * 2),
                            task_ids=torch.zeros(2, dtype=torch.long), task_mask=torch.zeros(2, dtype=torch.bool),
                            concept_targets=torch.zeros(2, 3), concept_mask=torch.zeros(2, 3, dtype=torch.bool),
                            modality_ids=torch.tensor([[0, 0, 999]] * 2),
                            token_type_ids=torch.tensor([[0, 0, 999]] * 2),
                            text_embeddings=None, text_mask=torch.zeros(2, dtype=torch.bool),
                            pair_ids=("fixture0", "fixture1"), sample_ids=("fixture0", "fixture1"),
                            token_wavelengths=None)
    batch = SimpleNamespace(stage2=stage2, questions=("short", "long"), answers=("A", "B"))
    output = bridge(batch)
    assert torch.isfinite(output["language_loss"])
    output["language_loss"].backward()
    assert torch.isfinite(tokens.grad).all()
    assert tokens.grad[:, :2].abs().sum() > 0
    assert tokens.grad[:, 2].eq(0).all()
    for parameter in (query.visual_projector.projection[1].weight,
                      query.query_former.learnable_queries,
                      query.output_projector[1].weight,
                      bridge.visual_to_language[1].weight):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0

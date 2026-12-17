"""Construct the token-routed agricultural language model from explicit settings."""
from __future__ import annotations

from dataclasses import fields

import torch

from agrimoe.models.language.qwen_bridge import QwenVisionLanguageBridge
from agrimoe.models.language.cached_visual_prefix_residual import install_cached_visual_prefix_residual
from agrimoe.models.moe.token_controller import QwenRevision2MoEController
from agrimoe.models.moe.token_router import Revision2SemanticMoEConfig
from agrimoe.models.query_former import DynamicQueryConfig, Stage2QueryModel, Stage2TrainingModel


def build_model(config: dict, vocabulary_size: int) -> QwenVisionLanguageBridge:
    query_config = DynamicQueryConfig(**config['queries'])
    query = Stage2QueryModel(
        visual_dim=256, hidden_dim=128, output_dim=256,
        num_tasks=6, concept_vocabulary_size=vocabulary_size,
        text_embedding_dim=2048, query_config=query_config, num_layers=2, num_heads=4,
    )
    query.set_concept_conditioning(False)
    if config.get('question_queries', 0):
        query.enable_r2s_repair(
            question_queries=config['question_queries'],
            visual_anchor=config.get('visual_anchor', True),
        )
    model = QwenVisionLanguageBridge.from_pretrained(
        Stage2TrainingModel(query), config['language_model'], query_output_dim=256,
        use_lora=True, lora_rank=config['lora_rank'], auxiliary_weight=0.0,
        max_answer_tokens=256, max_sequence_tokens=1024,
    )
    values = config['moe']
    if values['num_specialists'] != 4 or values['top_k'] != 2:
        raise ValueError('The release architecture requires four specialists and Top-2 dispatch')
    allowed = {item.name for item in fields(Revision2SemanticMoEConfig)}
    if set(values) - allowed - {'layer_fraction'}:
        raise ValueError('Unknown MoE configuration entries')
    moe = Revision2SemanticMoEConfig(
        hidden_size=int(model.language_model.config.hidden_size),
        num_tasks=6, num_concepts=vocabulary_size,
        **{key: value for key, value in values.items() if key != 'layer_fraction'},
    )
    model.moe_controller = QwenRevision2MoEController.install(
        model.language_model, moe, layer_fraction=values['layer_fraction'],
    )
    for layer in model.moe_controller.layers:
        layer.router.set_semantic_progress(0.0)
        layer.router.active_noise = 0.0
    if config.get('cached_visual_residual', False):
        install_cached_visual_prefix_residual(model)
    return model


def load_complete_checkpoint(model, path):
    """A complete state is mandatory so missing frozen weights cannot go unnoticed."""
    saved = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    if 'model' not in saved:
        raise ValueError(
            'Expected a release checkpoint with a complete model state. Historical delta '
            'checkpoints must be consolidated with their original parent weights first.'
        )
    model.load_state_dict(saved['model'], strict=True)
    return saved

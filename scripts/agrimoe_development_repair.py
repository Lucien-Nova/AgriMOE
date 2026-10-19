"""Opt-in repair helpers; never alter the frozen Track B modules on disk."""

from dataclasses import replace
from types import MethodType

import torch

from agrimoe.data import AgriculturalSemantics
from agrimoe.evaluation.formal_vlm import build_formal_prompt
from agrimoe.models.language.qwen_bridge import QwenVisionLanguageBridge


def left_pad_generation(inputs, attention_mask):
    if inputs.shape[:2] != attention_mask.shape:
        raise ValueError("Embedding/mask shapes differ")
    output = torch.zeros_like(inputs)
    mask = torch.zeros_like(attention_mask)
    for index in range(len(inputs)):
        valid = inputs[index][attention_mask[index].bool()]
        if not len(valid):
            raise ValueError("Empty generation prefix")
        output[index, -len(valid) :] = valid
        mask[index, -len(valid) :] = 1
    return output, mask


def repaired_language_inputs(self, visual_queries, query_mask, questions, answers):
    inputs, mask, labels = QwenVisionLanguageBridge._language_inputs(
        self,
        visual_queries,
        query_mask,
        questions,
        answers,
    )
    if answers is None:
        inputs, mask = left_pad_generation(inputs, mask)
    return inputs, mask, labels


def install_generation_repair(model):
    model._language_inputs = MethodType(repaired_language_inputs, model)


def sanitize_sample(sample, *, format_question=True):
    semantics = sample.stage2.semantics
    blind = AgriculturalSemantics(
        task_id=semantics.task_id,
        task_description=semantics.task_description,
    )
    stage2 = replace(sample.stage2, semantics=blind)
    question = sample.question
    if format_question:
        question = build_formal_prompt(
            question,
            answer_mode=sample.answer_mode,
            options=sample.options,
            valid_letters=sample.valid_letters,
        ).user
    return replace(sample, stage2=stage2, question=question)

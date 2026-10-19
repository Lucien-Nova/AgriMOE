"""Opt-in candidate scoring compatibility with left-padded generation inputs."""
from types import MethodType

import torch

from .qwen_bridge import QwenVisionLanguageBridge


def right_pad_candidate_inputs(inputs, mask):
    if inputs.ndim != 3 or inputs.shape[:2] != mask.shape:
        raise ValueError("candidate embedding/mask shapes differ")
    if not bool(((mask == 0) | (mask == 1)).all()):
        raise ValueError("candidate attention mask must be binary")
    packed = torch.zeros_like(inputs)
    packed_mask = torch.zeros_like(mask)
    for index in range(len(inputs)):
        valid = inputs[index][mask[index].bool()]
        if not len(valid):
            raise ValueError("empty candidate prefix")
        packed[index, :len(valid)] = valid
        packed_mask[index, :len(valid)] = 1
    return packed, packed_mask


def install_candidate_padding_fix(model: QwenVisionLanguageBridge):
    """Keep original candidate scoring right-packed without changing generation.

    The sealed scorer selects logits at valid_length - 1, which requires compact
    right padding. Its current input adapter is preserved, then only this call's
    inputs are compacted. Like the underlying route, concurrent calls on one
    model instance are unsupported.
    """
    if not isinstance(model, QwenVisionLanguageBridge):
        raise TypeError("expected QwenVisionLanguageBridge")
    if getattr(model, "_candidate_padding_v1_installed", False):
        return model
    original_score = model.score_candidate_first_tokens

    def score(self, batch, candidates):
        if getattr(self, "_candidate_padding_v1_active", False):
            raise RuntimeError("reentrant candidate scoring is unsupported")
        original_inputs = self._language_inputs

        def candidate_inputs(_self, *args, **kwargs):
            inputs, mask, labels = original_inputs(*args, **kwargs)
            if labels is not None:
                raise RuntimeError("first-token scoring unexpectedly received labels")
            inputs, mask = right_pad_candidate_inputs(inputs, mask)
            return inputs, mask, labels

        self._candidate_padding_v1_active = True
        self._language_inputs = MethodType(candidate_inputs, self)
        try:
            return original_score(batch, candidates)
        finally:
            self._language_inputs = original_inputs
            self._candidate_padding_v1_active = False

    model.score_candidate_first_tokens = MethodType(score, model)
    model._candidate_padding_v1_installed = True
    return model

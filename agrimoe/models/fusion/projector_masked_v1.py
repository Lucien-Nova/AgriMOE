"""Opt-in projector sanitation before masked padding enters nonlinear layers."""
from types import MethodType

import torch

from .projector import MultimodalProjector


def install_mask_safe_projector(projector: MultimodalProjector):
    if not isinstance(projector, MultimodalProjector):
        raise TypeError("expected MultimodalProjector")
    if getattr(projector, "_mask_safe_v1_installed", False):
        return projector
    original = projector.forward

    def forward(self, visual_tokens, visual_mask, modality_ids=None, token_type_ids=None):
        if visual_tokens.ndim != 3 or visual_tokens.shape[-1] != self.input_dim:
            raise ValueError("visual_tokens must have shape [B, N, input_dim]")
        if visual_mask.dtype != torch.bool or visual_mask.shape != visual_tokens.shape[:2]:
            raise ValueError("visual_mask must be bool with shape [B, N]")
        if not bool(torch.isfinite(visual_tokens[visual_mask]).all()):
            raise ValueError("valid visual tokens must be finite")
        clean_tokens = visual_tokens.masked_fill(~visual_mask[:, :, None], 0.)
        clean_ids = []
        for ids in (modality_ids, token_type_ids):
            if ids is not None:
                if ids.shape != visual_mask.shape or ids.dtype != torch.long:
                    raise ValueError("visual IDs must be long with shape [B, N]")
                ids = ids.masked_fill(~visual_mask, 0)
            clean_ids.append(ids)
        return original(clean_tokens, visual_mask, *clean_ids)

    projector.forward = MethodType(forward, projector)
    projector._mask_safe_v1_installed = True
    return projector

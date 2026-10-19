"""Bounded post-training expert-residual gates; public task IDs only, no label selector."""
from __future__ import annotations
import math
from types import MethodType
import torch
from torch import nn


def gate_values(layer, batch):
    logits = layer.residual_gate_logits
    if layer.residual_gate_kind == "global":
        return logits.sigmoid().expand(batch)
    context = layer.context
    if context is None:
        raise RuntimeError("Public task gate requires routing context")
    ids, mask = context.task_ids, context.task_mask
    if ids.shape != (batch,) or mask.shape != (batch,):
        raise ValueError("Public task ID/mask shape differs")
    if bool(((ids < 0) | (ids >= len(logits))).masked_select(mask).any()):
        raise ValueError("Public task ID outside registered task set")
    safe = ids.masked_fill(~mask, 0)
    predicted = logits[safe].sigmoid()
    return torch.where(mask, predicted, predicted.new_full((batch,), layer.residual_gate_initial))


def install_bounded_residual_gates(model, kind, *, initial=0.95, num_tasks=6):
    if kind not in {"global", "public_task"} or not 0 < initial < 1 or num_tasks != 6:
        raise ValueError("Fixed bounded residual gate specification required")
    controller = getattr(model, "moe_controller", None)
    if controller is None or not controller.layers:
        raise ValueError("Existing expert residual layers required")
    # Freeze all inherited parameters before installing the only trainable tensors.
    model.requires_grad_(False).eval()
    installed = []
    for layer in controller.layers:
        if hasattr(layer, "residual_gate_logits"):
            raise ValueError("Residual gate already installed")
        original_forward = type(layer).forward
        reference = next(layer.shared_expert.parameters())
        count = 1 if kind == "global" else num_tasks
        layer.residual_gate_logits = nn.Parameter(
            torch.full(
                (count,),
                math.log(initial / (1 - initial)),
                device=reference.device,
                dtype=torch.float32,
            )
        )
        layer.residual_gate_kind = kind
        layer.residual_gate_initial = initial

        def forward(self, hidden_states, _forward=original_forward):
            shared = []
            # Capture the already-computed shared FFN once; never evaluate it twice.
            handle = self.shared_expert.register_forward_hook(
                lambda module, args, output: shared.append(output)
            )
            try:
                full = _forward(self, hidden_states)
            finally:
                handle.remove()
            if len(shared) != 1:
                raise RuntimeError("Expected one shared FFN call per residual block")
            base = shared[0]
            gate = gate_values(self, hidden_states.shape[0]).to(base.dtype)[:, None, None]
            return base + gate * (full - base)

        layer.forward = MethodType(forward, layer)
        installed.append(layer.residual_gate_logits)
    return installed


def inherited_parameters(model):
    return {
        name: value
        for name, value in model.named_parameters()
        if not name.endswith(".residual_gate_logits")
    }

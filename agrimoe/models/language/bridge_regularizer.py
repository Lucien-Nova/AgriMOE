"""Opt-in, checkpoint-compatible fix for Qwen bridge regularizer lifetime."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import MethodType
from typing import Any

import torch

from agrimoe.data import VisionLanguageBatch
from agrimoe.models.moe.qwen import QwenSemanticMoEController

from .qwen_bridge import QwenVisionLanguageBridge


class _ForwardController:
    """Capture the differentiable regularizer before the real route clears context."""

    def __init__(self, controller: QwenSemanticMoEController) -> None:
        self.controller = controller
        self.loss: torch.Tensor | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.controller, name)

    @contextmanager
    def route(self, *args: Any, **kwargs: Any) -> Iterator[None]:
        self.loss = None
        try:
            with self.controller.route(*args, **kwargs):
                yield
                self.loss = self.controller.auxiliary_loss()
        except BaseException:
            self.loss = None
            raise

    def auxiliary_loss(self) -> torch.Tensor:
        if self.loss is None:
            raise RuntimeError("regularizer requires a completed route in this forward")
        loss, self.loss = self.loss, None
        return loss


def _forward_with_regularizer(
    model: QwenVisionLanguageBridge,
    forward: Callable[[VisionLanguageBatch], dict[str, Any]],
    batch: VisionLanguageBatch,
) -> dict[str, Any]:
    controller = model.moe_controller
    if controller is None:
        return forward(batch)
    if isinstance(controller, _ForwardController):
        raise RuntimeError("regularizer lifecycle fix does not support reentrant forward")
    proxy = _ForwardController(controller)
    model.moe_controller = proxy
    try:
        return forward(batch)
    finally:
        proxy.loss = None
        model.moe_controller = controller


class QwenVisionLanguageBridgeRegularizerV1(QwenVisionLanguageBridge):
    """Original bridge API/state_dict with in-context MoE regularization.

    Like the underlying route controller, concurrent forwards on one instance
    are unsupported. Generation uses the original controller without capture.
    """

    def forward(self, batch: VisionLanguageBatch) -> dict[str, Any]:
        return _forward_with_regularizer(self, super().forward, batch)


def install_regularizer_lifecycle_fix(
    model: QwenVisionLanguageBridge,
) -> QwenVisionLanguageBridge:
    """Idempotently wrap an existing bridge's forward in place and return it.

    Install after constructing the bridge and before compilation/parallel
    wrapping. No modules, parameters or buffers are added; existing state_dict
    checkpoints remain strict-load compatible. Only training/evaluation forward
    is wrapped, not generate or candidate-scoring APIs.
    """
    if not isinstance(model, QwenVisionLanguageBridge):
        raise TypeError("expected a QwenVisionLanguageBridge instance")
    if isinstance(model, QwenVisionLanguageBridgeRegularizerV1) or getattr(
        model, "_regularizer_lifecycle_v1_installed", False
    ):
        return model
    original_forward = model.forward

    def forward(self: QwenVisionLanguageBridge, batch: VisionLanguageBatch) -> dict[str, Any]:
        return _forward_with_regularizer(self, original_forward, batch)

    model.forward = MethodType(forward, model)
    model._regularizer_lifecycle_v1_installed = True
    return model


__all__ = [
    "QwenVisionLanguageBridgeRegularizerV1",
    "install_regularizer_lifecycle_fix",
]

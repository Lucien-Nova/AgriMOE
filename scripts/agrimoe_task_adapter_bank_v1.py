"""Inference-only, public-task routing between two small-checkpoint banks.

This is explicitly NOT a single-checkpoint method: both parent and adapted
small checkpoints (roughly 37 MB each in the intended deployment) are retained
as CPU snapshots, while only one base model is instantiated. Callers supply
trusted, already-loaded local state mappings; this module never loads paths.
Activation is in-place and must not overlap another activation or inference.
"""

from collections.abc import Mapping
from numbers import Integral
from typing import Literal

import torch
from torch import nn

BankName = Literal["parent", "adapted"]


def bank_for_task(task_id: object) -> BankName:
    """Route scalar integer task 1 to parent, and tasks 0, 2..5 to adapted."""
    if isinstance(task_id, torch.Tensor):
        if task_id.ndim != 0 or task_id.dtype == torch.bool:
            raise ValueError("task_id must be a scalar integer in 0..5 (not bool)")
        try:
            torch.iinfo(task_id.dtype)
        except TypeError as exc:
            raise ValueError("task_id must have integer dtype") from exc
        if task_id.device.type == "meta":
            raise ValueError("task_id must contain a concrete integer")
        task_id = task_id.item()
    if isinstance(task_id, bool) or not isinstance(task_id, Integral):
        raise ValueError("task_id must be a scalar integer in 0..5 (not bool)")
    if not 0 <= task_id <= 5:
        raise ValueError("task_id must be in 0..5")
    return "parent" if task_id == 1 else "adapted"


def _require_eval(model: nn.Module) -> None:
    if any(module.training for module in model.modules()):
        raise ValueError("TaskAdapterBank is inference only; call model.eval() first")


def _validate_tensor(name: str, value: object) -> None:
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"state {name!r} must be a tensor")
    if value.device.type == "meta" or value.layout != torch.strided or value.is_quantized:
        raise ValueError(f"state {name!r} must be a concrete dense unquantized tensor")


def _validate_target(model_state: Mapping, bank: Mapping) -> None:
    missing = set(bank) - set(model_state)
    if missing:
        raise ValueError(f"bank keys missing from model: {sorted(missing)}")
    for name, value in bank.items():
        target = model_state[name]
        _validate_tensor(name, target)
        if target.shape != value.shape:
            raise ValueError(f"shape mismatch for {name!r}")
        if target.dtype != value.dtype:
            raise ValueError(f"dtype mismatch for {name!r}")


class TaskAdapterBank:
    """Own two detached CPU snapshots of a matching subset of model state.

    Unowned parameters and buffers are not copied. No training flags,
    requires_grad flags, or parameter objects are changed. Construction does
    not activate either bank. Input mappings and tensors may be discarded or
    mutated by the caller after construction without changing the snapshots.
    """

    def __init__(self, model: nn.Module, parent_state: Mapping, adapted_state: Mapping):
        _require_eval(model)
        if not isinstance(parent_state, Mapping) or not isinstance(adapted_state, Mapping):
            raise ValueError("both banks must be state mappings")
        if not parent_state or set(parent_state) != set(adapted_state):
            raise ValueError("banks must have identical nonempty keys")
        if any(not isinstance(name, str) or not name for name in parent_state):
            raise ValueError("bank keys must be nonempty state names")
        for name, parent in parent_state.items():
            adapted = adapted_state[name]
            for value in (parent, adapted):
                _validate_tensor(name, value)
                if (value.is_floating_point() or value.is_complex()) and not bool(
                    torch.isfinite(value).all()
                ):
                    raise ValueError(f"non-finite bank tensor {name!r}")
            if parent.shape != adapted.shape:
                raise ValueError(f"bank shape mismatch for {name!r}")
            if parent.dtype != adapted.dtype:
                raise ValueError(f"bank dtype mismatch for {name!r}")
        _validate_target(model.state_dict(), parent_state)
        self._model = model
        self._banks = {
            bank_name: {name: value.detach().cpu().clone() for name, value in state.items()}
            for bank_name, state in (("parent", parent_state), ("adapted", adapted_state))
        }

    def activate(self, task_id: object) -> BankName:
        """Validate then copy only owned states; return the selected bank name."""
        selected = bank_for_task(task_id)
        _require_eval(self._model)
        state = self._model.state_dict()
        bank = self._banks[selected]
        _validate_target(state, bank)
        with torch.no_grad():
            for name, value in bank.items():
                state[name].copy_(value)
        return selected

"""Explicit persistent-AdamW step auditing with an explicit micro-batch count per update."""

from __future__ import annotations

import math

import torch


class AccumulatedStepAudit:
    def __init__(self, model, optimizer, names):
        self.model, self.optimizer, self.names = model, optimizer, list(names)
        parameters = dict(model.named_parameters())
        if not names or len(names) != len(set(names)) or not set(names) <= parameters.keys():
            raise ValueError("Invalid parameter whitelist")
        if optimizer.state:
            raise ValueError("Each arm requires fresh optimizer state")
        self.steps = {name: 0 for name in names}
        self.completed = 0
        self.frozen = {
            name: (value, value._version, value.dtype, tuple(value.shape))
            for name, value in model.state_dict(keep_vars=True).items()
            if name not in names
        }

    def _guard(self):
        parameters = dict(self.model.named_parameters())
        if {n for n, p in parameters.items() if p.requires_grad} != set(self.names):
            raise ValueError("Trainable whitelist changed")
        optimized = [p for group in self.optimizer.param_groups for p in group["params"]]
        if len(optimized) != len(self.names) or {id(p) for p in optimized} != {
            id(parameters[n]) for n in self.names
        }:
            raise ValueError("Optimizer whitelist changed")
        state = self.model.state_dict(keep_vars=True)
        for name, (value, version, dtype, shape) in self.frozen.items():
            current = state[name]
            if (
                current is not value
                or current._version != version
                or current.dtype != dtype
                or tuple(current.shape) != shape
            ):
                raise ValueError("Frozen object/version/dtype/shape changed")
        for name in self.names:
            step = self.optimizer.state.get(parameters[name], {}).get("step", 0)
            if float(step) != self.steps[name]:
                raise ValueError("Persistent optimizer step state changed/reset")
        return parameters, optimized

    def step(self, losses, micro_count=4):
        if type(micro_count) is not int or micro_count <= 0:
            raise ValueError("Positive micro count required")
        parameters, optimized = self._guard()
        for p in parameters.values():
            p.grad = None
        values = []
        for loss in losses():
            if len(values) >= micro_count:
                raise ValueError("Micro/backward budget exceeded")
            if loss.ndim != 0 or not bool(torch.isfinite(loss)):
                raise ValueError("Invalid scalar loss")
            values.append(float(loss.detach()))
            (loss / micro_count).backward()
        if len(values) != micro_count:
            raise ValueError("Exact registered micro count required")
        if any(p.grad is not None for n, p in parameters.items() if n not in self.names):
            raise ValueError("Frozen parameter gradient")
        with_grad = [p for p in optimized if p.grad is not None]
        if not with_grad or any(not bool(torch.isfinite(p.grad).all()) for p in with_grad):
            raise ValueError("Missing/nonfinite active gradients")
        unused = [n for n in self.names if parameters[n].grad is None]
        before_unused = {n: parameters[n].detach().clone() for n in unused}
        norm = float(torch.nn.utils.clip_grad_norm_(optimized, 1.0, error_if_nonfinite=True))
        clipped = math.sqrt(sum(float(p.grad.detach().double().square().sum()) for p in with_grad))
        self.optimizer.step()
        for name in self.names:
            parameter = parameters[name]
            state = self.optimizer.state.get(parameter, {})
            expected = self.steps[name] + int(parameter.grad is not None)
            if float(state.get("step", 0)) != expected:
                raise ValueError("Optimizer step increment differs")
            self.steps[name] = expected
            if not bool(torch.isfinite(parameter).all()):
                raise ValueError("Nonfinite parameter")
            for value in state.values():
                if isinstance(value, torch.Tensor) and not bool(torch.isfinite(value).all()):
                    raise ValueError("Nonfinite optimizer state")
            if name in unused and not torch.equal(parameter, before_unused[name]):
                raise ValueError("Unused parameter changed")
        self._guard()
        self.completed += 1
        return {
            "step": self.completed,
            "backward_calls": micro_count,
            "optimizer_updates": 1,
            "micro_losses": values,
            "grad_norm_before_clip": norm,
            "grad_norm_after_clip": clipped,
            "parameters_without_gradient": unused,
            "optimizer_parameter_steps": dict(self.steps),
        }

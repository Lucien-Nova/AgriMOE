"""Audit stored frozen weights without relying on transient inference/meta tensors."""

from __future__ import annotations

import hashlib
import json


def _hooks(hook):
    if hook is None:
        return
    for child in getattr(hook, "hooks", ()):
        yield from _hooks(child)
    yield hook


def stored_parameters(model):
    """Resolve Accelerate meta placeholders to the original CPU weight mapping."""
    result = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            raise RuntimeError(f"Trainable parameter in frozen inference: {name}")
        if parameter.device.type != "meta":
            result[name] = parameter
            continue
        parts = name.split(".")
        weight = None
        for split in range(len(parts) - 1, -1, -1):
            parent = model.get_submodule(".".join(parts[:split])) if split else model
            relative = ".".join(parts[split:])
            for hook in _hooks(getattr(parent, "_hf_hook", None)):
                mapping = getattr(hook, "weights_map", None)
                if not getattr(hook, "offload", False) or mapping is None:
                    continue
                try:
                    weight = mapping[relative]
                except KeyError:
                    continue
                break
            if weight is not None:
                break
        if weight is None or weight.device.type != "cpu":
            raise RuntimeError(f"Unresolved CPU-stored frozen parameter: {name}")
        if weight.requires_grad:
            raise RuntimeError(f"Trainable stored parameter: {name}")
        if weight.shape != parameter.shape or weight.dtype != parameter.dtype:
            raise RuntimeError(f"Stored parameter schema differs: {name}")
        result[name] = weight
    if not result:
        raise RuntimeError("Frozen model has no parameters")
    if any(module.training for module in model.modules()):
        raise RuntimeError("Frozen model is not in evaluation mode")
    return result


def _version(tensor):
    try:
        return tensor._version
    except RuntimeError as error:
        if "Inference tensors do not track version counter" not in str(error):
            raise
        return None


def parameter_fingerprint(parameters):
    import torch

    digest = hashlib.sha256()
    for name, tensor in sorted(parameters.items()):
        header = json.dumps([name, list(tensor.shape), str(tensor.dtype)]).encode()
        digest.update(len(header).to_bytes(8, "little"))
        digest.update(header)
        value = tensor.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8).numpy()
        digest.update(memoryview(value))
    return digest.hexdigest()


class FrozenStreamingGuard:
    """Cheap stored-weight checks per sample; complete byte checks at arm boundaries."""

    def __init__(self, model):
        self.model = model
        self.parameters = stored_parameters(model)
        self.versions = {name: _version(value) for name, value in self.parameters.items()}
        # Unversioned stored tensors require byte checks, not an assumed unchanged value.
        self.unversioned = {n: t for n, t in self.parameters.items() if self.versions[n] is None}
        self.unversioned_sha256 = (
            parameter_fingerprint(self.unversioned) if self.unversioned else None
        )
        self.sha256 = parameter_fingerprint(self.parameters)

    def check(self, *, full=False):
        current = stored_parameters(self.model)
        if set(current) != set(self.parameters):
            raise RuntimeError("Frozen parameter names changed")
        for name, tensor in current.items():
            before = self.parameters[name]
            if tensor.shape != before.shape or tensor.dtype != before.dtype:
                raise RuntimeError(f"Frozen parameter schema changed: {name}")
            if tensor.data_ptr() != before.data_ptr() or _version(tensor) != self.versions[name]:
                raise RuntimeError(f"Frozen stored parameter changed: {name}")
        if (
            self.unversioned
            and parameter_fingerprint({n: current[n] for n in self.unversioned})
            != self.unversioned_sha256
        ):
            raise RuntimeError("Unversioned frozen parameter bytes changed")
        if full and parameter_fingerprint(current) != self.sha256:
            raise RuntimeError("Frozen parameter bytes changed")
        return self.sha256

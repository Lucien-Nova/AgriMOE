"""Validate diagnostic tensors against the actual hashed training-phase audit."""

from __future__ import annotations

import hashlib


def validate_delta_tensors(state: dict, phase: dict, role_for_name) -> dict:
    import torch

    roles = phase["roles"]
    if len(roles) != len(set(roles)):
        raise ValueError("Duplicate registered training role")
    names = {role: [] for role in roles}
    parameters = dict.fromkeys(roles, 0)
    for name, value in state.items():
        role = role_for_name(name)
        if role not in names:
            raise ValueError("Delta contains a tensor outside the registered roles")
        if (not isinstance(value, torch.Tensor) or value.dtype != torch.float32
                or not torch.isfinite(value).all()):
            raise ValueError("Delta dtype or finite-value contract differs")
        names[role].append(name)
        parameters[role] += value.numel()
    counts = {role: len(values) for role, values in names.items()}
    digests = {role: hashlib.sha256("\n".join(values).encode()).hexdigest()
               for role, values in names.items()}
    if (not state or counts != phase["trainable_tensors"]
            or parameters != phase["trainable_parameters"]
            or digests != phase["trainable_names_sha256"]):
        raise ValueError("Delta role counts, parameter counts or names differ from training audit")
    return {"tensor_count": len(state), "parameter_count": sum(parameters.values()),
            "role_tensors": counts, "role_parameters": parameters,
            "role_names_sha256": digests, "dtype": "torch.float32", "all_finite": True}
